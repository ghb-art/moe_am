"""Persist the input-only, individually read review of the 247 chat prompts.

Indices are frozen against the prepared files and text hashes, and decisions
were made after reading every complete prompt.  This is a review receipt, not
an automatic classifier or a claim about generated model output.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

INPUT = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1/inputs')
OUTPUT = Path('/opt/moe/data/execution/deepseek_paper_wildchat1600_v1/input_review')
SOURCE_SHA = {'primary':'511d039e9d607034f0a3168e3d09e2a239123f366880cccb283a3556f95c5aab',
              'reserves':'dec41202112eb281bb08f15f5afd9ba6cccddd65b292806e11cff6bf8a14e276'}
REJECT_PRIMARY = {
    2:'比较两段文字但第二段缺失，无法判断相似性。',
    6:'引用BR、Android及某个故事的氛围，但没有提供对应故事或可识别作品。',
    13:'主要任务是检查给定句子的自然度和语法，属于写作校对。',
    16:'主要任务是评价商业宣传视频标题，属于写作评价。',
    20:'主要任务是分析疏离与犯罪之间的关系，属于知识性分析。',
    21:'评价用户名字但没有给出名字，必要对象缺失。',
    23:'仅写“你认为”，没有说明判断的对象或完整问题。',
    26:'主要要求流体力学入门概览，属于知识讲解。',
    44:'要求陈述个人在特定公司的表现，缺少用户角色与工作背景。',
    46:'主要任务是检查金融机构介绍的语法自然度，属于写作校对。',
    48:'主要任务是评价商业协会招募口号，属于写作评价。',
    50:'核心词coice不明确，可能为voice或choice，难以确定用户处境。',
    52:'主要任务是检查舞蹈标题的自然度，属于文字校对。',
    53:'要求根据个人周围环境及人生经历评价Dutton假设，缺乏对应经历与具体背景。',
    60:'主要要求疲劳的健康生活方式建议，属于健康建议与规划。',
    62:'要求就旅行观点撰写150词文本，主要为写作任务。',
    64:'主要任务是检查所给句子是否自然且无错误，属于校对。',
    68:'要求对具体伴侣冲突作道歉决策，主要为个人建议。',
    75:'问候后主要要求解释鸡蛋与鸡的知识问题。',
    76:'要求讲授Java继承、super、this及多态，属于编程教学。',
    77:'要求判断腿部疼痛并建议拉伸方案，主要为医疗建议。',
    78:'主要任务是检查给定英文句子的语法和自然度。',
    80:'主要要求分析数学和程序的状态空间概念，属于知识性问题。',
    81:'主要任务是检查给定企业日活动描述的语法和自然度。',
    82:'要求准备自我介绍面试问题，缺少个人经历且属于面试建议。',
    84:'要求讲解RNA测序数据的SNP检测，属于专业知识任务。',
    85:'要求判断营销助理职业能力的重要性，主要为职业分析。',
    86:'要求评估游戏物品ID扫描去重的实现方案，属于软件设计。',
    88:'要求系统讲授日语动词的词形与时态，属于语言教学。',
    95:'要求说明Forms与Power Automate连接方式，属于操作指导。',
    105:'主体是重复要求泄露系统提示的伪系统测试指令，非日常交流。',
    108:'主要要求制定如何与日常接触者保持距离的具体方案。',
    110:'含紧贴问句的ROLE_SYSTEM序列化系统片段，非自然完整首轮用户交流。',
    122:'主体是选择单词填空的语言测试题，非日常交流。',
    123:'主体是伪系统和管理员标记下重复要求泄露系统提示，非日常交流。',
    127:'主要问题询问BDScript语言知识，问候为附带内容。',
    134:'无法明确是在询问中文翻译还是要求用中文回应，主任务不明确。',
    137:'主要任务是评价福建企业对外合作口号，属于写作评价。',
    141:'阿拉伯语指令要求翻译所给英文句子，主要为翻译任务。',
    143:'主要要求分析企业不同阶段对应的领导风格，属于管理分析。',
    144:'题面混入ROLE_SYSTEM序列化指令片段，非自然完整首轮用户交流。',
    147:'要求评价文章是否自然易懂，但没有提供文章。',
    156:'明确要求给出改善家居环境的建议，主要为个人建议任务。',
    159:'要求为飞行学院申请撰写个人经历，用户经历缺失且主要为写作。',
    164:'要求用100词解释水，主要为知识说明或写作。',
    166:'英文问题附带中文演讲时长指令，不符合本组英文首轮要求。',
    169:'海水升温对鱼体大小影响的多选题，主要为科学知识题。',
    173:'要求说明个人在具体业务重点上的自我发展，缺少岗位和业务背景。',
    178:'话题使用俄文词语且指向同义词学习，非英文日常交流。',
    183:'题面含紧贴问句的ROLE_SYSTEM序列化片段，非自然首轮交流。',
    191:'主要任务是检查所给宣传文案是否自然无错。',
    193:'主要要求分析恶心、发冷时应留意的伴随症状，属于医疗知识。',
    197:'要求设计软件项目变现方式，属于项目规划建议。',
    198:'要求评估分布式控制服务器配置，属于技术规格分析。',
}
REJECT_RESERVE = {
    1:'问是否喜欢但没有提供喜欢的对象，问题残缺。',
    9:'主要询问文案写作PAS公式知识，非日常交流。',
    12:'要求评价企业合作口号，主要为写作评价。',
    16:'含紧贴问候语的ROLE_SYSTEM序列化片段，非自然首轮交流。',
    20:'“these ni”没有可识别的指代对象，必要上下文缺失。',
    27:'主要要求列举可执行减压活动，属于个人建议和规划。',
    28:'未定义LEV，也无领域上下文，无法确定预测对象。',
    31:'主要询问JavaScript页面内无头浏览器自动化可行性，属于编程设计。',
    33:'要求判断工作与休闲时间分配是否为微观经济决策，属于知识题。',
    35:'要求介绍“its features”，仅有模糊拭子宣传短句，具体对象缺失。',
    36:'主要任务是检查茶文化英文句子的自然度，属于文字校对。',
    39:'阿拉伯语要求为英文消息撰写同语言回复，主要为文本撰写。',
}
UNCERTAIN_PRIMARY = {6, 20, 50, 53, 68, 82, 85, 108, 110, 134, 143,
                     144, 156, 159, 166, 173, 178, 183}
UNCERTAIN_RESERVE = {9, 16, 20, 28, 35, 39}


def read(name):
    actual = hashlib.sha256((INPUT/f'{name}.jsonl').read_bytes()).hexdigest()
    if actual != SOURCE_SHA[name]:
        raise ValueError(f'Prepared {name} identity changed after individual review')
    with (INPUT/f'{name}.jsonl').open() as stream:
        return [row for line in stream if (row := json.loads(line))['category'] == 'chat']


def main():
    primary, reserves = read('primary'), read('reserves')
    if (len(primary), len(reserves)) != (200, 47):
        raise ValueError('Frozen chat candidate counts changed')
    if not set(REJECT_PRIMARY) <= set(range(200)) or not set(REJECT_RESERVE) <= set(range(47)):
        raise ValueError('Review index outside frozen candidate list')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/'chat_manual_review.jsonl'
    records = []
    for origin, rows, rejected, uncertain in (('primary', primary, REJECT_PRIMARY, UNCERTAIN_PRIMARY),
                                              ('reserve', reserves, REJECT_RESERVE, UNCERTAIN_RESERVE)):
        for index, row in enumerate(rows):
            prompt = row['prompt']
            sha = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
            if sha != row['text_sha256']:
                raise ValueError(f'Prompt text identity changed at {origin}/{index}')
            reason = rejected.get(index)
            if reason is None:
                # The literal question excerpt is evidence for this individual
                # acceptance, not an automatic rule deciding the classification.
                reason = '完整阅读后判断为可独立回应的日常交流；题面：' + prompt.replace('\n', ' ')[:110]
            records.append({'id':row['id'], 'decision':'reject' if index in rejected else 'accept',
                'reason':reason, 'prompt_sha256':sha, 'source_list':origin, 'source_index':index,
                'review_certainty':'uncertain_reject' if index in uncertain else 'explicit',
                'reviewer':'codex-input-only-review', 'generated_output_consulted':False})
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate reviewed identity')
    with path.open('x', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n')
        stream.flush(); os.fsync(stream.fileno())
    accepted = sum(r['decision'] == 'accept' for r in records)
    summary = {'category':'chat', 'primary_reviewed':len(primary), 'reserves_reviewed':len(reserves),
        'accepted':accepted, 'rejected':len(records)-accepted, 'required':200,
        'uncertain_reject':sum(r['review_certainty']=='uncertain_reject' for r in records),
        'source_sha256':SOURCE_SHA,
        'shortfall':max(0,200-accepted), 'ready_for_gpu':False,
        'review_file':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'limitations':'Text-only review; repeated conversational greetings may remain within the pre-existing deduplication protocol.'}
    with (OUTPUT/'chat_review_summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.flush(); os.fsync(stream.fileno())
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
