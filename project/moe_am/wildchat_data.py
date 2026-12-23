"""Input-only WildChat preparation for the independent BF16 coarse bank.

No model forward, CUDA initialization or download occurs on import.  Source
Parquet is read with bounded HTTP ranges; only eligible user inputs and source
coordinates are retained.  The eight intent labels are experiment rules, not
labels supplied by WildChat.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import time
import urllib.request

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .coarse_sources import (EvaluationExclusion, allocate_quotas, input_ids_sha,
                             normalize_text, text_sha, word_5grams)

REPO = 'yuntian-deng/WildChat-4.8M'
REVISION = '264a684493dd7740541fa23a5310580a86b6f609'
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation',
              'planning', 'chat')
POOL_MINIMUM = 1000
POOL_MAXIMUM = 1250
POOL_RECORD_LIMIT = 50_000
SCHEMA = 'wildchat-inputs-bf16-coarse-v1'
RULE_VERSION = 'first-user-explicit-intent-v4'
RATE = 8 << 20
BLOCK_BYTES = 8 << 20
NEAR_THRESHOLD = 'word5gram Jaccard>=0.90, NFKC/casefold/whitespace, digits preserved'


def _spec():
    from . import wildchat_spec
    return wildchat_spec


def length_bin(number):
    if type(number) is not int or not 1 <= number <= 512:
        raise ValueError('Complete native prompt length must be1..512')
    return next(i for i, upper in enumerate((64, 128, 256, 512)) if number <= upper)


def quality_reason(text):
    """Conservative input checks, independent of any generated answer."""
    if not isinstance(text, str) or not text.strip():
        return 'empty_input'
    if '\x00' in text or text.count('\ufffd') > max(1, len(text) // 100):
        return 'damaged_unicode'
    # Long repeated characters/short word cycles are mechanical repetitions;
    # short inputs, source code and mathematical punctuation are not rejected
    # merely because they are short or contain many non-alphabetic characters.
    if re.search(r'(.)\1{127,}', text, flags=re.DOTALL):
        return 'mechanical_character_repetition'
    words = normalize_text(text).split()
    if len(words) >= 64:
        for period in range(1, 9):
            if sum(w == words[i % period] for i, w in enumerate(words)) >= .95 * len(words):
                return 'mechanical_word_repetition'
    missing = (
        r'\b(?:attached|uploaded)\s+(?:image|photo|screenshot|file|pdf|document|attachment)\b',
        r'\b(?:image|photo|screenshot|attachment|pdf)\s+(?:above|attached|uploaded)\b',
        r'\b(?:previous|earlier)\s+(?:answer|response|message|conversation|tool result)\b',
        r'\b(?:according to|using|based on)\s+(?:the\s+)?(?:tool output|tool result)\b',
        r'^\s*(?:continue|go on|do the same|try again)\s*[.!]?\s*$',
    )
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in missing):
        return 'missing_context_or_attachment'
    if re.fullmatch(r'\s*(?:tl;?dr|briefly\s+summari[sz]e|summari[sz]e)\s*[:.!?]?\s*',text,flags=re.I):
        return 'missing_promised_source_text'
    if re.fullmatch(r'(?:correct|check)\s+(?:(?:the|my)\s+)?(?:grammar|spelling)(?:\s+(?:of|in|for)\s+(?:(?:this|the following)(?:\s+(?:text|sentence|paragraph))?))?\s*[:.!?]*',_intent_lead(text),flags=re.I):
        return 'missing_grammar_source_text'
    # A deictic source request is not complete when its promised text is
    # absent. This does not reject short self-contained source strings.
    if re.search(r'\b(?:translate|summari[sz]e|proofread|extract|correct|rewrite)\b',text,flags=re.I):
        tail = re.search(r'\b(?:the\s+)?(?:following(?:\s+(?:text|passage|sentence|paragraph|couplet))?|text below|passage below)\b([^\n:]*)[:\n](.*)$',text,flags=re.I|re.S)
        if tail and not tail.group(2).strip(' \t\r\n:.!?'):
            return 'missing_promised_source_text'
        if re.fullmatch(r'\s*(?:(?:please|can you|could you)\s+)?(?:translate|summari[sz]e|proofread|rewrite)\s+(?:this|the following(?:\s+(?:text|passage|sentence|paragraph|couplet))?)(?:\s+(?:to|into|in)\s+[\w -]+)?\s*[:.!?]?\s*',text,flags=re.I):
            return 'missing_promised_source_text'
        if re.search(r'\b(?:translate|summari[sz]e|proofread)\b.*\bthe following\b',text,flags=re.I|re.S):
            # "Can you translate the following Arabic couplet into an English
            # poem?" supplies a description but no actual couplet.
            if not re.search(r'[:\n]|["“”\u2018\u2019]',text):
                return 'missing_promised_source_text'
    return None


def _intent_lead(text):
    """Normalize wrappers for matching only; never rewrite the actual prompt."""
    lead=text.strip().lstrip('\ufeff').strip()
    for _ in range(8):
        newer=re.sub(r'^(?:hi|hello|hey)[!,.:\s]+','',lead,flags=re.I)
        newer=re.sub(r"^(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+you\s+|(?:i|we)\s+(?:want|need|would like|wanna)(?:\s+you)?\s+(?:to\s+)?|help\s+me\s+(?:to\s+)?)",'',newer,flags=re.I)
        newer=newer.strip().lstrip('\ufeff').strip()
        if newer==lead:break
        lead=newer
    return lead.casefold()


def _specific_task_head(low):
    """Disambiguate two overloaded task words using their requested object.

    A prose simplification is not algebra, and a video script is not an
    executable script. Source/output-format keywords cannot change the task.
    None means that the unchanged generic rules should handle the request.
    """
    head=re.sub(r'^how (?:can|do|should) i\s+','',low)
    if re.match(r'^simplify\b',head):
        tail=re.sub(r'^simplify\s*','',head)
        if re.match(r'^(?:(?:the|this|my|a)\s+)?(?:text(?:\s+language)?|language|wording|prose|sentence|paragraph|caption)\b',tail) or re.match(r'^with\s+(?:one|a single)\s+word\b',tail):
            return [('writing','simplify prose/text wording')]
        code_object=re.search(r'\b(?:code|plantuml|program|script|algorithm|regex|regular expression|sql query)\b',tail[:160])
        function_implementation=(re.search(r'\b(?:python|javascript|typescript|java|rust|c\+\+)\b.{0,40}\bfunction\b',tail[:160])
                                 or re.search(r'\bfunction\b.{0,120}(?:\bdef\b|\breturn\b|=>|\{)',tail))
        if code_object or function_implementation:
            return [('code','simplify explicitly identified code')]
        explicit_math=re.search(r'\b(?:expression|equation|polynomial|fraction|radical|algebraic|ratio)\b',tail[:160])
        math_syntax=re.search(r'\\(?:frac|sqrt|sum|prod)|\b(?:sin|cos|tan|log|ln|sqrt)\s*\(|\b[a-z]\s*\([^)]*\)\s*=',tail)
        logic_remainder=re.sub(r'\b(?:this|and|or|not|true|false)\b|\b[a-z]\b|[\s()&|!:.]','',tail)
        boolean_expression=(not logic_remainder and re.search(r'\b(?:and|or|not)\b',tail)
                            and re.search(r'[()&|]',tail) and len(re.findall(r'\b[a-z]\b',tail))>=2)
        short_expression=(re.fullmatch(r'[\s0-9A-Za-z+\-*/^=().,{}\[\]_$\\]+[.!?]?',tail) is not None
                          and re.search(r'[A-Za-z]{4,}',tail) is None
                          and (re.search(r'\d|[+*/^=]',tail) is not None or re.fullmatch(r'\s*[A-Za-z]\s*',tail)))
        if explicit_math or math_syntax or short_expression or boolean_expression:
            return [('math','simplify explicitly mathematical expression')]
        return []
    if re.match(r'^(?:write|draft|compose|create|generate)\b',head):
        instruction=head.split('\n',1)[0]
        script=re.search(r'\bscript\b',instruction)
        if script:
            before=instruction[:script.start()]
            format_only=re.search(r'\bpython\s+list(?:\s+of\s+dictionaries|\s+containing|\s+with)\b',before)
            programming_prefix=(re.search(r'\b(?:python|bash|shell|javascript|typescript|java|powershell|perl|ruby|lua|batch)\b',before) and not format_only)
            executable_action=re.search(r'\b(?:download(?:s|ed|ing)?|upload(?:s|ed|ing)?|scrap(?:e|es|ed|ing)|pars(?:e|es|ed|ing)|automat(?:e|es|ed|ing)|transcod(?:e|es|ed|ing)|ffmpeg)\b',instruction)
            media_script=(re.search(r'\b(?:video|youtube|tiktok|film|movie|podcast|screenplay|theatre|theater)\s+(?:video\s+)?script\b',instruction)
                          or re.search(r'\bscript\s+(?:for|of|about)\b.{0,700}\b(?:video|youtube|tiktok|film|movie|podcast|scene|dialogue|narration|commercial)\b',instruction))
            if media_script and not programming_prefix and not executable_action:
                return [('writing','generate media/narrative script; structured output is format only')]
    return None


def _explicit_hits(low):
    """Return a single explicit primary intent, evidence and a broad topic.

    Leading task verbs distinguish e.g. translating code from implementing
    code.  Content-domain words alone do not make a writing request a math or
    code request.  Unknown intent is excluded, never used as a chat catch-all.
    """
    specific=_specific_task_head(low)
    if specific is not None:return specific
    primary = (
        ('translation', r'^(?:translate|correct (?:the )?(?:grammar|spelling)|check (?:the )?(?:grammar|spelling)|proofread|explain (?:the )?grammar|identify (?:the )?(?:language|part of speech)|translation (?:of|to|into))\b'),
        ('summary', r'^(?:(?:briefly|concisely)\s+)?(?:summari[sz]e|extract|tldr|tl;dr|give (?:me )?(?:a )?(?:brief |short )?(?:summary|synopsis)|provide (?:a )?(?:brief |short )?(?:summary|synopsis)|identify (?:all |the )?(?:entities|keywords|key points))\b'),
        ('writing', r'^(?:write|draft|compose|rewrite|rephrase|paraphrase|create|generate|tell)\b.{0,130}\b(?:story|poem|poetry|essay|email|letter|article|paragraph|speech|dialogue|fiction|song|lyrics|joke|novel|blog|narrative|advertisement|terms\s*(?:&|and)\s*conditions|polic(?:y|ies))\b'),
        ('writing', r'^(?:an?\s+)?(?:email|letter|story|poem|privacy policy|terms\s*(?:&|and)\s*conditions)\b'),
        ('code', r'^(?:(?:how (?:can|do|should) i|help me)\s+)?(?:write|create|generate|implement|debug|fix|refactor|optimi[sz]e|explain|analy[sz]e|convert|design|build|develop|help)\b.{0,130}\b(?:code|function|program|script|algorithm|python|javascript|typescript|java|c\+\+|sql|html|css|bash|rust|error|exception|stack ?trace|regex|regular expression|api)\b'),
        ('code', r'^(?:an?\s+)?(?:python|javascript|typescript|java|sql|bash|rust)\s+(?:script|program|function|query|code)\b'),
        ('math', r'^(?:(?:how (?:can|do|should) i|help me)\s+)?(?:solve|calculate|compute|simplify|integrate|differentiate|factor(?:i[sz]e)?|prove|evaluate|find (?:the )?(?:value|sum|product|probability|derivative|integral|limit|root|solution))\b'),
        ('planning', r'^(?:plan|recommend|suggest|advise|analy[sz]e|compare|evaluate (?:the )?(?:pros|benefits|risks)|give (?:me )?(?:some )?advice|advice\b|help me (?:plan|decide|choose)|what should i|how should i|how (?:can|do) i)\b'),
        ('planning', r'^(?:give|show|list|provide)\s+(?:me\s+)?(?:some\s+|a list of\s+|free\s+|the best\s+|an?\s+)?(?:apps|applications|tools|options|recommendations|suggestions|tips|ways|plans)\b'),
    )
    hits = [(category, re.search(pattern, low, flags=re.DOTALL)) for category, pattern in primary]
    hits = [(category, match.group(0)) for category, match in hits if match]
    # "risk\nfactor for this condition" uses factor as a noun, not a
    # factorization instruction. Likewise evaluating pros/cons is planning.
    if re.match(r'^factor(?:i[sz]e)?\s+(?:for|of|in|and|to)\b',low):
        hits=[(c,e) for c,e in hits if c!='math']
    if re.match(r'^evaluate\s+(?:the\s+)?(?:pros|cons|benefits|risks)\b',low):
        hits=[(c,e) for c,e in hits if c!='math']
    if any(c in ('code','math') for c,_ in hits):
        # The generic "how can I" wrapper is not itself a planning intent
        # when the explicit action is writing code or solving mathematics.
        hits = [(c,e) for c,e in hits if c != 'planning']
    return hits


def classify(text):
    """Match explicit actions, then cautious question/social fallbacks.

    If the initial clause has an explicit instruction, later quoted source
    content cannot override it. Only an unmatched background prefix permits
    searching sentence/line boundaries for an explicit instruction.
    """
    low=_intent_lead(text)
    embedded=re.search(r'(?m)^\s*(?:user|assistant|system|human|ai|u|a)\s*:',low)
    if embedded:
        # A quoted dialogue is evidence supplied to an outer request, never
        # an instruction from the current user by itself. In particular an
        # embedded assistant's "How can I assist you?" is not a planning
        # request. Restrict intent to a clear task preceding the transcript.
        prefix=low[:embedded.start()].strip()
        if not prefix:
            return None,'embedded_transcript_ambiguous_intent',None
        result=classify(prefix)
        if result[0] is None or result[0]=='chat':
            return None,'embedded_transcript_ambiguous_intent',None
        return result
    hits=_explicit_hits(low)
    instruction=low
    if not hits:
        parts=re.split(r'(?<=[.!?])\s+|\n+',low)
        boundary_hits=[]
        for part in parts[1:12]:
            candidate=_intent_lead(part)
            found=_explicit_hits(candidate)
            if not found and candidate in ('simplify','simplify this'):
                body=re.sub(r'(?m)^\s*simplify(?:\s+this)?\s*$','',low).strip()
                found=_specific_task_head('simplify '+body) or []
            if found:
                boundary_hits.extend(found)
                if not instruction or instruction==low:instruction=candidate
        hits=boundary_hits
    # A coordinated instruction such as "summarize and translate" is two
    # primary tasks. Inspect only its pre-source instruction, not text quoted
    # after a colon/newline.
    head=re.split(r'[:\n]',instruction,maxsplit=1)[0]
    for part in re.split(r'\b(?:and then|and|then|also)\s+',head)[1:]:
        hits.extend(_explicit_hits(_intent_lead(part)))
    if hits:
        if len({x[0] for x in hits}) == 1:
            category, evidence = hits[0]
        else:
            return None, 'ambiguous_primary_intent', None
    elif re.search(r'\b(?:traceback|syntaxerror|typeerror|segmentation fault)\b', low) and (
            '```' in text or re.search(r'\b(?:debug|fix|error|why|help)\b', low)):
        category, evidence = 'code', 'explicit program failure with code/error evidence'
    elif re.search(r'\b(?:how many|how much|what is the probability)\b', low) and len(re.findall(r'\d+', low)) >= 2:
        category, evidence = 'math', 'numeric word problem and quantitative question'
    elif (re.match(r'^let\b',low) and len(re.findall(r'\d+',low))>=2
          and re.search(r'\b(?:prob|probability|equation|events|value|sum|product)\b',low)
          and re.search(r'\b(?:what is|find|calculate|how many|how much)\b',low)):
        category,evidence='math','Let-form quantitative problem, mathematical terms and at least two numerals'
    elif (re.match(r"^(?:how are you|how is your day|what(?:'s| is) your name|tell me about yourself|let(?:'s| us) (?:talk|chat)|talk (?:to|with) me|i (?:feel|am feeling|just wanted to chat)|i(?:'m| am) (?:bored|happy|sad|excited)|do you (?:like|enjoy|think|have feelings)|would you rather)",low)
          or re.fullmatch(r'(?:hi|hello|hey)(?:[!,.:\s]+(?:there|friend|everyone|chatgpt))?[!.\s]*',text.strip(),flags=re.I)):
        category, evidence = 'chat', 'explicit social or open conversational request'
    elif re.match(r'^(?:what|who|when|where|why|which|explain|define|describe|tell me about|give me information about|how (?:long|old|does|is|are|did|many|much))\b', low):
        category, evidence = 'knowledge', 'explicit factual or explanatory question'
    else:
        return None, 'unclassified_or_context_ambiguous', None
    topic_rules = {
        'code': (('python', r'python'), ('web', r'javascript|typescript|html|css|react|web'), ('database', r'\bsql\b|database'), ('systems', r'c\+\+|\brust\b|\bbash\b|linux')),
        'math': (('algebra', r'algebra|equation|polynomial|\bx\s*[=+−-]'), ('geometry', r'geometry|triangle|circle|angle|area'), ('probability', r'probability|random|dice|cards'), ('calculus', r'integral|derivative|differentiat|integrat|limit')),
        'knowledge': (('science', r'physics|chemistry|biology|universe|planet|scientific'), ('history', r'history|historical|century|war|empire'), ('technology', r'computer|internet|technology|machine learning'), ('culture', r'culture|language|literature|music|art\b')),
        'writing': (('creative', r'story|poem|fiction|song|novel|joke'), ('professional', r'email|letter|advertisement|speech|terms|polic'), ('expository', r'essay|article|blog|paragraph')),
        'summary': (('extraction', r'extract|entities|keywords'), ('summary', r'summari|summary|synopsis')),
        'translation': (('translation', r'translat'), ('grammar', r'grammar|spell|proofread|part of speech')),
        'planning': (('work', r'business|career|job|work|marketing'), ('life', r'travel|trip|exercise|diet|study|learn|health'), ('decision', r'compare|choose|decide|risk|pros|cons')),
        'chat': (('personal', r'feel|happy|sad|excited|bored'), ('social', r'chat|talk|hello|hi\b|hey\b'), ('hypothetical', r'would you|do you')),
    }
    topic = next((name for name, pattern in topic_rules[category] if re.search(pattern, low)), category + '_general')
    return category, evidence[:180], topic


def standardize(row, shard, index, tokenize):
    """Read only the first user turn; assistant content is never a prompt."""
    if not isinstance(row, dict) or not isinstance(row.get('conversation'), list):
        return None, 'invalid_conversation'
    messages = row['conversation']
    first = next((m for m in messages if isinstance(m, dict) and m.get('role') == 'user'), None)
    if first is None:
        return None, 'no_user_turn'
    text = first.get('content')
    reason = quality_reason(text)
    if reason:
        return None, reason
    language = first.get('language') or row.get('language')
    if not isinstance(language, str) or language.strip().casefold() not in ('english', 'en'):
        return None, 'not_english_first_user'
    category, evidence, topic = classify(text)
    if category is None:
        return None, evidence
    ids = list(tokenize(text))
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('Native tokenizer returned invalid IDs')
    if len(ids) > 512:
        return None, 'full_prompt_over512'
    turns = sorted({str(m['turn_identifier']) for m in messages if isinstance(m, dict)
                    and m.get('turn_identifier') is not None and str(m['turn_identifier']).strip()})
    coordinate = {'repo': REPO, 'revision': REVISION, 'shard': shard, 'row_index': index,
                  'first_user_turn_identifier': str(first.get('turn_identifier') or ''),
                  'turn_identifiers': turns, 'conversation_hash': row.get('conversation_hash')}
    rid = 'wildchat:' + digest([REVISION, shard, index, coordinate['first_user_turn_identifier']])[:24]
    return {'id': rid, 'dataset': 'wildchat', 'category': category, 'domain': category,
            'prompt': text, 'input_ids': ids, 'input_ids_sha256': input_ids_sha(ids),
            'text_sha256': text_sha(text), 'normalized_text_sha256': text_sha(normalize_text(text)),
            'original_token_length': len(ids), 'truncated_token_length': len(ids), 'truncated': False,
            'length_bin': length_bin(len(ids)), 'topic': topic, 'source': coordinate,
            'classification': {'method': RULE_VERSION, 'evidence': evidence, 'topic': topic},
            'quality': {'passed': True, 'rule_version': RULE_VERSION,
                        'first_user_only': True, 'language': language}}, None


class GroupPool:
    """Bounded, incrementally grouped candidate inputs; no quadratic matrix."""
    def __init__(self, records=(), parents=None):
        self.records, self.parents = [], []
        self.turns, self.texts, self.inputs = {}, {}, {}
        self.grams, self.inverted = [], defaultdict(list)
        self._canonical_by_root, self._group_counts = {}, Counter()
        for record in records:
            self._append(record)
        if parents is not None:
            if len(parents) != len(self.records) or any(type(x) is not int or not 0 <= x < len(parents) for x in parents):
                raise ValueError('Invalid resumed conversation grouping')
            self.parents = list(parents)
            for index in range(len(parents)):
                self.find(index)
            self._canonical_by_root = {}
            for index in range(len(parents)):
                root = self.find(index)
                old = self._canonical_by_root.get(root)
                if old is None or self.records[index]['id'] < self.records[old]['id']:
                    self._canonical_by_root[root] = index
            self._group_counts = Counter(self.records[index]['category'] for index in self._canonical_by_root.values())

    def find(self, index):
        seen, path = set(), []
        while self.parents[index] != index:
            if index in seen:
                raise ValueError('Cyclic grouping checkpoint')
            seen.add(index);path.append(index)
            index = self.parents[index]
        for item in path:self.parents[item] = index
        return index

    def _append(self, row):
        if len(self.records) >= POOL_RECORD_LIMIT:
            raise RuntimeError('Bounded input grouping pool reached50000 distinct-text records; preserve checkpoint')
        index = len(self.records)
        self.records.append(row); self.parents.append(index)
        self._canonical_by_root[index] = index
        self._group_counts[row['category']] += 1
        for turn in row['source'].get('turn_identifiers', ()):
            self.turns.setdefault(turn, index)
        self.texts.setdefault(row['normalized_text_sha256'], index)
        self.inputs.setdefault(row['input_ids_sha256'], index)
        grams = word_5grams(row['prompt']); self.grams.append(grams)
        for gram in grams:
            self.inverted[gram].append(index)
        return index

    def matching(self, row):
        matched = {self.turns[t] for t in row['source'].get('turn_identifiers', ()) if t in self.turns}
        for table, key in ((self.texts, row['normalized_text_sha256']), (self.inputs, row['input_ids_sha256'])):
            if key in table:
                matched.add(table[key])
        grams = word_5grams(row['prompt'])
        overlap = Counter()
        for gram in grams:
            overlap.update(self.inverted.get(gram, ()))
        for other, intersection in overlap.items():
            n = len(self.grams[other])
            if min(len(grams), n) * 10 < max(len(grams), n) * 9:
                continue
            if intersection * 10 >= (len(grams) + n - intersection) * 9:
                matched.add(other)
        return sorted(matched)

    def add(self, row, maximum=POOL_MAXIMUM):
        matched = self.matching(row)
        if matched:
            # Keep distinct-text near-duplicate/turn aliases in the grouping
            # index. Discarding B in an A~B~C chain would otherwise fail to
            # connect C when A and C are below the threshold. Exact text/ID
            # duplicates need only the existing identical shingle entry.
            if (row['normalized_text_sha256'] not in self.texts
                    and row['input_ids_sha256'] not in self.inputs):
                matched.append(self._append(row))
            roots = sorted({self.find(i) for i in matched})
            parent = min(roots)
            canonical = min((self._canonical_by_root[r] for r in roots), key=lambda i:self.records[i]['id'])
            for index in roots:
                self._group_counts[self.records[self._canonical_by_root.pop(index)]['category']] -= 1
                self.parents[index] = parent
            self._canonical_by_root[parent] = canonical
            self._group_counts[self.records[canonical]['category']] += 1
            # Shared turn identifiers on a later source row can connect a
            # future row to this existing group even when no new input is kept.
            for turn in row['source'].get('turn_identifiers', ()):
                self.turns.setdefault(turn, parent)
            return False, 'same_conversation_or_duplicate', parent
        if self.counts()[row['category']] >= maximum:
            return False, 'category_candidate_capacity', None
        index = self._append(row)
        return True, None, index

    def canonical(self):
        groups = defaultdict(list)
        for index in range(len(self.records)):
            groups[self.find(index)].append(index)
        result = []
        for indices in groups.values():
            canonical = min(indices, key=lambda i: self.records[i]['id'])
            row = dict(self.records[canonical])
            members = sorted(self.records[i]['id'] for i in indices)
            row['document_group'] = 'wildchat-group-' + digest(members)[:24]
            row['group_member_count'] = len(indices)
            result.append(row)
        return sorted(result, key=lambda r: r['id'])

    def counts(self):
        return self._group_counts.copy()


def _rng(*parts):
    return random.Random(int(digest([17, *parts])[:32], 16))


def stratified_take(rows, number, category, purpose):
    """Length strata, then topic strata; equal-priority deterministic draws."""
    bins = defaultdict(list)
    for row in rows:
        bins[row['length_bin']].append(row)
    quotas = allocate_quotas({k: len(v) for k, v in bins.items()}, number)
    chosen = []
    for bin_id in sorted(bins):
        by_topic = defaultdict(list)
        for row in bins[bin_id]:
            by_topic[row['topic']].append(row)
        quota = quotas[bin_id]
        # Some tiny length strata have more topics than slots. Preserve a
        # random but frozen topic order rather than silently over-allocating.
        names = sorted(by_topic); _rng(category, purpose, bin_id, 'topic-order').shuffle(names)
        if len(names) > quota:
            chosen_topics = names[:quota]
            topic_quotas = {name: 1 for name in chosen_topics}
        else:
            topic_quotas = allocate_quotas({k: len(v) for k, v in by_topic.items()}, quota)
        for name in sorted(topic_quotas):
            part = sorted(by_topic[name], key=lambda x: x['id'])
            _rng(category, purpose, bin_id, name).shuffle(part)
            chosen.extend(part[:topic_quotas[name]])
    _rng(category, purpose, 'order').shuffle(chosen)
    if len(chosen) != number or len({x['document_group'] for x in chosen}) != number:
        raise ValueError('Stratified sample has incorrect size/group identities')
    return chosen, {'length_quotas': quotas, 'number': number}


def _candidate_minimums(minimum=None):
    """Default to the approved category policy; explicit integers stay uniform."""
    if minimum is None:
        result=dict(_spec().CANDIDATE_MINIMUMS)
    elif type(minimum)is int:
        result={category:minimum for category in CATEGORIES}
    else:
        raise ValueError('Candidate minimum must be None or an explicit integer')
    if set(result)!=set(CATEGORIES) or any(type(v)is not int or v<1 for v in result.values()):
        raise ValueError('Every category needs an explicit positive candidate minimum')
    return result


def _candidate_shortages(counts, minimums):
    return {category:{'required':minimums[category],'available':counts.get(category,0),
                       'shortfall':minimums[category]-counts.get(category,0)}
            for category in CATEGORIES if counts.get(category,0)<minimums[category]}


def select_requests(pool, *, build_number=125, validation_number=10, minimum=None):
    rows = pool.canonical() if isinstance(pool, GroupPool) else list(pool)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['category']].append(row)
    minimums=_candidate_minimums(minimum)
    if set(grouped)-set(CATEGORIES):
        raise ValueError('Unexpected candidate category outside the fixed eight intents')
    shortages=_candidate_shortages({c:len(v) for c,v in grouped.items()},minimums)
    if shortages:
        raise ValueError('Insufficient independent candidate groups: '+json.dumps(shortages,sort_keys=True))
    build, validation, audit = [], [], {}
    for category in CATEGORIES:
        # Validation is selected and removed at group level before the build
        # sample. Both selections precede every model forward.
        held, held_audit = stratified_take(grouped[category], validation_number, category, 'validation')
        held_groups = {r['document_group'] for r in held}
        eligible = [r for r in grouped[category] if r['document_group'] not in held_groups]
        source, build_audit = stratified_take(eligible, build_number, category, 'build')
        for rank, row in enumerate(source, 1):
            stage = next(n for n in (200, 400, 800, 1000) if rank <= n // 8)
            build.append(dict(row, split='build', stage_rank=rank, first_stage=stage))
        validation.extend(dict(row, split='validation', stage_rank=None) for row in held)
        audit[category] = {'candidate_groups': len(grouped[category]),
                           'required_candidate_groups':minimums[category], 'build': build_audit,
                           'validation': held_audit}
    build.sort(key=lambda r: (r['stage_rank'], CATEGORIES.index(r['category'])))
    validation.sort(key=lambda r: (CATEGORIES.index(r['category']), r['id']))
    selected = build + validation
    if len({r['document_group'] for r in selected}) != len(selected):
        raise ValueError('Conversation/near-duplicate group leaked across selected requests')
    return build, validation, audit


class RangeReader(io.RawIOBase):
    """Seekable Parquet source backed by two bounded, single-connection blocks."""
    def __init__(self, url, size, *, lease=None, block_bytes=BLOCK_BYTES, opener=None):
        self.url, self.size, self.lease = url, int(size), lease
        self.block_bytes, self.position = block_bytes, 0
        self.blocks = OrderedDict(); self.range_receipts = []
        self.opener = opener or urllib.request.urlopen

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        new = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset if whence == 2 else -1
        if not 0 <= new <= self.size:
            raise ValueError('Source seek outside declared size')
        self.position = new
        return new

    def _block(self, start):
        if start in self.blocks:
            self.blocks.move_to_end(start)
            return self.blocks[start]
        check_lease(self.lease)
        stop = min(start + self.block_bytes, self.size) - 1
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{stop}',
            'User-Agent': 'moe-am-wildchat-fixed-coarse/1.0', 'Accept-Encoding': 'identity'})
        with self.opener(request, timeout=25) as response:
            status = getattr(response, 'status', response.getcode())
            expected = f'bytes {start}-{stop}/{self.size}'
            if status != 206 or response.headers.get('Content-Range') != expected:
                raise ValueError('WildChat source did not honor the exact bounded range')
            payload = bytearray(); began = time.monotonic()
            while len(payload) < stop - start + 1:
                check_lease(self.lease)
                part = response.read(min(64 << 10, stop - start + 1 - len(payload)))
                if not part:
                    raise ValueError('Truncated WildChat source range')
                payload.extend(part)
                deadline = began + len(payload) / RATE
                while time.monotonic() < deadline:
                    check_lease(self.lease); time.sleep(max(0., min(.1, deadline - time.monotonic())))
        result = bytes(payload)
        self.range_receipts.append({'start': start, 'end': stop, 'bytes': len(result),
                                    'sha256': hashlib.sha256(result).hexdigest()})
        self.blocks[start] = result
        while len(self.blocks) > 2:
            self.blocks.popitem(last=False)
        return result

    def readinto(self, target):
        if self.position == self.size:
            return 0
        amount, done = min(len(target), self.size - self.position), 0
        while done < amount:
            start = self.position // self.block_bytes * self.block_bytes
            block = self._block(start)
            offset = self.position - start
            size = min(amount - done, len(block) - offset)
            target[done:done+size] = block[offset:offset+size]
            done += size; self.position += size
        return done


def source_files(lease=None):
    check_lease(lease)
    url = f'https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}?blobs=true'
    request = urllib.request.Request(url, headers={'User-Agent': 'moe-am-wildchat-fixed-coarse/1.0'})
    with urllib.request.urlopen(request, timeout=25) as response:
        payload = response.read(4 << 20)
    body = json.loads(payload)
    if body.get('sha') != REVISION or body.get('private') or body.get('gated') not in (False, None):
        raise ValueError('WildChat public snapshot identity/access differs')
    rows = []
    for row in body.get('siblings', ()):
        name = row.get('rfilename', '')
        if name.startswith('data/') and name.endswith('.parquet'):
            lfs = row.get('lfs', {})
            if not isinstance(row.get('size'), int) or not isinstance(lfs.get('sha256'), str):
                raise ValueError('WildChat shard is missing official size/SHA metadata')
            rows.append({'path': name, 'bytes': row['size'], 'sha256': lfs['sha256']})
    if len(rows) != 86 or sum(r['bytes'] for r in rows) != 15_282_293_424:
        raise ValueError('Pinned WildChat file inventory differs')
    rows.sort(key=lambda x: x['path']); random.Random(17).shuffle(rows)
    return rows, {'repo': REPO, 'revision': REVISION, 'metadata_sha256': hashlib.sha256(payload).hexdigest(),
                  'files': rows, 'order': 'sorted paths shuffled by random.Random(17)',
                  'read_mode': 'bounded HTTP Range Parquet; no complete shard persisted'}


def _jsonl_rows(path):
    """Read physical JSONL lines; Unicode separators inside strings are data."""
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def old_evaluation_records(tokenizer):
    """Keep the existing one-hundred GSM8K inputs outside every new pool."""
    paths = (
        Path('/opt/moe/data/results/deepseek_history_prediction_v2/requests.jsonl'),
        Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1/new_requests.jsonl'))
    parquet = Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1/source/gsm8k_test.parquet')
    import pyarrow.parquet as pq
    if not parquet.is_file() or sha_file(parquet) != 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59':
        raise ValueError('Verified existing GSM8K source is needed to exclude the original inputs')
    questions = pq.read_table(parquet, columns=['question']).to_pylist()
    records = []
    for path in paths:
        for row in _jsonl_rows(path):
            if row.get('dataset') != 'gsm8k': continue
            text = row.get('prompt') or questions[row['source']['row_index']]['question']
            ids = list(tokenizer.encode(text, add_special_tokens=True, truncation=False))
            if text_sha(text) != row['text_sha256'] or ids != row['input_ids']:
                raise ValueError('Protected GSM8K prompt/encoding differs')
            records.append(dict(row, prompt=text))
    if len(records) != 100 or len({r['id'] for r in records}) != 100:
        raise ValueError('Exactly the existing one-hundred independent GSM8K inputs must be excluded')
    return records, {'requests': 100, 'files': {str(p): sha_file(p) for p in (*paths, parquet)}}


def _append_json(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n')


def _append_grouped(pool, row, stream, counts):
    """Persist every indexed text, including transitive near-duplicate aliases."""
    before = len(pool.records)
    added, reason, index = pool.add(row)
    for appended in pool.records[before:]:
        _append_json(stream, appended)
        counts['candidate_records'] += 1
        counts['candidate_group_starts' if added else 'duplicate_alias_records'] += 1
    return added, reason, index


def _restore_pool(state, pool_path):
    """Discard only this preparation's uncommitted tail and restore its index."""
    pool_path = Path(pool_path)
    if not pool_path.exists() or pool_path.stat().st_size < state['pool_bytes']:
        raise ValueError('Committed candidate pool is missing/truncated')
    with pool_path.open('r+b') as stream:
        stream.truncate(state['pool_bytes'])
    pool = GroupPool(_jsonl_rows(pool_path), state['parents'])
    aliases = state.get('turn_aliases', {})
    if any(not isinstance(k,str) or type(v) is not int or not 0 <= v < len(pool.records)
           for k,v in aliases.items()):
        raise ValueError('Committed turn alias points outside its candidate index')
    pool.turns.update(aliases)
    return pool


def _atomic_jsonl(path, rows):
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for row in rows)
    tmp = Path(path).with_suffix('.jsonl.partial')
    with tmp.open('w') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def verify_prepared():
    spec = _spec(); receipt = read_json(spec.ROOT/'prepare_complete.json')
    if not receipt.get('passed') or receipt.get('schema') != SCHEMA or receipt.get('rules_sha256') != sha_file(__file__):
        raise ValueError('WildChat preparation source/receipt differs')
    for item in receipt['outputs'].values():
        if sha_file(item['path']) != item['sha256']:
            raise ValueError('Prepared WildChat artifact changed')
    return receipt


def prepare(lease=None):
    """Resume input-only scanning, group first, then freeze all1080 requests."""
    spec = _spec(); check_lease(lease)
    if (spec.ROOT/'prepare_complete.json').exists():
        return verify_prepared()
    spec.budget(64 << 20)
    directory = spec.ROOT/'inputs'; directory.mkdir(parents=True, exist_ok=True)
    from .history_data import _tokenizer
    tokenizer, fingerprint = _tokenizer(spec.MODEL)
    tokenize = lambda text: tokenizer.encode(text, add_special_tokens=True, truncation=False)
    protected, protected_receipt = old_evaluation_records(tokenizer)
    exclusion = EvaluationExclusion(protected)
    source_path = directory/'source_inventory.json'
    if source_path.exists():
        inventory = read_json(source_path); files = inventory['files']
        if inventory.get('revision') != REVISION or inventory.get('repo') != REPO or len(files) != 86:
            raise ValueError('Resumed source inventory identity differs')
    else:
        files, inventory = source_files(lease); atomic_json(source_path, inventory)
    review_path = directory/'formal_review.json'
    if not review_path.is_file():
        raise ValueError('Complete selected-input semantic review before preparing final inputs')
    review = read_json(review_path)
    if review.get('candidate_pool_sha256') != sha_file(directory/'candidate_pool.jsonl'):
        raise ValueError('Semantic review belongs to a different candidate pool')
    minimums=_candidate_minimums()
    binding = {'source_inventory_sha256': sha_file(source_path), 'tokenizer': fingerprint,
               'rules_sha256': sha_file(__file__), 'protected_inputs': protected_receipt,
               'minimum_groups_per_category': minimums, 'pool_capacity_per_category': POOL_MAXIMUM,
               'formal_review_sha256':sha_file(review_path)}
    state_path, pool_path = directory/'scan_checkpoint.json', directory/'candidate_pool.jsonl'
    filter_path = directory/'filter_audit.jsonl'
    counts = Counter(); start_shard = start_row = 0
    if state_path.exists():
        state = read_json(state_path)
        if state['binding'] != binding:
            raise ValueError('WildChat scan configuration changed during resume')
        if not filter_path.exists() or filter_path.stat().st_size < state['filter_bytes']:
            raise ValueError('Committed filter audit is missing/truncated')
        with filter_path.open('r+b') as stream: stream.truncate(state['filter_bytes'])
        pool = _restore_pool(state, pool_path)
        # Turn aliases from duplicate rows are needed to preserve transitive
        # grouping across a process restart, even though duplicates are not
        # stored as separate candidate inputs.
        counts.update(state['counts']); start_shard, start_row = state['next_shard'], state['next_row']
    else:
        pool = GroupPool()
    import pyarrow.parquet as pq
    range_audits = []
    began = time.monotonic()
    with pool_path.open('a', encoding='utf-8') as destination, filter_path.open('a', encoding='utf-8') as filters:
        def checkpoint(shard_id, next_row):
            destination.flush(); os.fsync(destination.fileno())
            filters.flush(); os.fsync(filters.fileno())
            check_lease(lease); spec.budget()
            atomic_json(state_path, {'binding': binding, 'next_shard': shard_id, 'next_row': next_row,
                'parents': pool.parents, 'turn_aliases': pool.turns, 'pool_bytes': pool_path.stat().st_size,
                'filter_bytes':filter_path.stat().st_size,
                'counts': dict(counts), 'candidate_groups': dict(pool.counts()), 'at': now()})
            print(json.dumps({'phase':'wildchat_input_scan','source_rows':counts['source_rows'],
                'candidate_groups':dict(pool.counts()),'next_shard':shard_id,'next_row':next_row}), flush=True)
        complete = not _candidate_shortages(pool.counts(),minimums)
        for shard_id in range(start_shard, len(files)):
            if complete: break
            item = files[shard_id]
            url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item["path"]}'
            reader = RangeReader(url, item['bytes'], lease=lease)
            with reader:
                parquet = pq.ParquetFile(reader)
                names = set(parquet.schema_arrow.names)
                if not {'conversation', 'language', 'conversation_hash'} <= names:
                    raise ValueError('Pinned WildChat source schema differs')
                position = 0
                for batch in parquet.iter_batches(batch_size=64,
                        columns=['conversation', 'language', 'conversation_hash'], use_threads=False):
                    check_lease(lease)
                    for source in batch.to_pylist():
                        index = position; position += 1
                        if shard_id == start_shard and index < start_row: continue
                        counts['source_rows'] += 1
                        row, reason = standardize(source, item['path'], index, tokenize)
                        if row is not None:
                            reason = exclusion.reason(row, row['input_ids_sha256'])
                            if reason is None:
                                added, reason, _ = _append_grouped(pool, row, destination, counts)
                        counts[reason or 'accepted_candidate'] += 1
                        if reason:
                            _append_json(filters, {'shard':item['path'],'row_index':index,'reason':reason,
                                'id':row['id'] if row is not None else None,
                                'text_sha256':row['text_sha256'] if row is not None else None})
                        if counts['source_rows'] % 2048 == 0:
                            checkpoint(shard_id, position)
                        # Computing canonical groups only after an accepted or
                        # bridging row avoids classifying model output or
                        # allocating an unbounded all-source index.
                        if row is not None and reason is None:
                            complete = not _candidate_shortages(pool.counts(),minimums)
                            if complete: break
                    if complete: break
                range_audits.append({'shard':item['path'],'official_sha256':item['sha256'],
                    'official_bytes':item['bytes'],'ranges':reader.range_receipts,
                    'bytes_read':sum(r['bytes'] for r in reader.range_receipts),'rows_consumed':position})
                checkpoint(shard_id if complete else shard_id + 1, position if complete else 0)
                atomic_json(directory/'latest_range_audit.json', {'read_mode':'no complete shard saved',
                    'attempt_ranges':range_audits, 'at':now()})
        if not complete:
            raise ValueError('Pinned WildChat source exhausted with insufficient independent groups: '
                             +json.dumps(_candidate_shortages(pool.counts(),minimums),sort_keys=True))
    grouped = pool.canonical()
    build, validation, allocation = select_requests(grouped)
    from .wildchat_review import apply_review
    build, validation, review_audit = apply_review(grouped, build, validation, review)
    # Formal review is reproducible and input-only: rerun every fixed rule,
    # native encoding and cross-split isolation before authorizing collection.
    rechecks = []
    for row in build + validation:
        check_lease(lease)
        category, evidence, topic = classify(row['prompt'])
        if (quality_reason(row['prompt']) is not None or category != row['category']
                or evidence != row['classification']['evidence'] or topic != row['topic']
                or list(tokenize(row['prompt'])) != row['input_ids']
                or exclusion.reason(row, row['input_ids_sha256']) is not None):
            raise ValueError('Formal input failed independent rule/encoding recheck: '+row['id'])
        rechecks.append({'id':row['id'],'category':category,'passed':True,
                         'review':'fixed rule replay, exact encoding, group isolation; not human ground-truth labels'})
    outputs = {}
    for name, rows in (('build', build), ('validation', validation)):
        path = directory/(name+'.jsonl'); _atomic_jsonl(path, rows)
        outputs[name] = {'path':str(path),'sha256':sha_file(path),'requests':len(rows)}
    audit_path = directory/'sampling_audit.json'
    atomic_json(audit_path, {'passed':True, 'schema':SCHEMA, 'binding':binding,
        'source_counts':dict(counts),'grouped_candidate_counts':dict(Counter(r['category'] for r in grouped)),
        'allocation':allocation,'candidate_minimums':minimums,'formal_rechecks':rechecks,
        'semantic_review':review_audit,'seed':17,
        'groups_before_sampling':True,'near_duplicate_rule':NEAR_THRESHOLD,
        'first_user_only':True,'no_chat_template':True,'all_selected_input_ids_saved':True,
        'stages':{str(n):[r['id'] for r in build if r['stage_rank'] <= n//8] for n in (200,400,800,1000)},
        'scan_seconds_this_attempt':time.monotonic()-began,
        'distribution':'balanced experiment categories within a bounded source-prefix pool; not whole-WildChat random sampling',
        'labels':'fixed experiment intent rules, not WildChat-provided or human-validated labels',
        'rule_review':'all1080 selected inputs rechecked before any model generation',
        'model_outputs_not_used_for_selection':True})
    outputs['audit'] = {'path':str(audit_path),'sha256':sha_file(audit_path)}
    outputs['candidate_pool'] = {'path':str(pool_path),'sha256':sha_file(pool_path)}
    outputs['filters'] = {'path':str(filter_path),'sha256':sha_file(filter_path)}
    outputs['source'] = {'path':str(source_path),'sha256':sha_file(source_path)}
    outputs['semantic_review'] = {'path':str(review_path),'sha256':sha_file(review_path)}
    receipt = {'passed':True,'schema':SCHEMA,'rules_sha256':sha_file(__file__),
        'model_revision':spec.REVISION,'source_repo':REPO,'source_revision':REVISION,
        'build_requests':len(build),'validation_requests':len(validation),
        'outputs':outputs,'completed_at':now()}
    atomic_json(spec.ROOT/'prepare_complete.json', receipt); spec.budget()
    return receipt
