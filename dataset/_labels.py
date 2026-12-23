"""First-user intent rules from the experimental wildchat_data module."""

import re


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
