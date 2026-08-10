"""
fix_figure_positions.py
修复 report_final_v7.docx 中的图表问题，生成 report_final_v8.docx

修复内容：
1. 图6（SHAP蜂群图）图片嵌入正文段落 → 提取为独立空段落
2. 图2标题错别字 "1999-025年" → "1999-2025年"
3. 表4标题格式 "表4" → "表 4"（与其他表格标题格式统一）
"""
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from copy import deepcopy

INPUT  = r'd:\Projects\Reward\report_final_v7.docx'
OUTPUT = r'd:\Projects\Reward\report_final_v8.docx'

doc = Document(INPUT)
paras = doc.paragraphs

# ────────────────────────────────────────────────
# FIX 1: 提取图6图片——从正文段落分离为独立空段落
# ────────────────────────────────────────────────
print('=== FIX 1: 分离图6图片 ===')

fig6_para = None
fig6_idx = None
for i, p in enumerate(paras):
    blips = p._p.findall('.//' + qn('a:blip'))
    if blips and '经度' in p.text and 'SHAP' in p.text:
        fig6_para = p
        fig6_idx = i
        print(f'  找到 P{i:03d}：含图片 + 正文 "经度（平均|SHAP|..." ')
        print(f'  正文文字（前80字）：{p.text[:80]}')
        break

if fig6_para is None:
    print('  ERROR: 未找到含图6的正文段落！请检查文档。')
else:
    p_elem = fig6_para._p

    # 找出含图片的所有直接子 w:r 元素（即含有 w:drawing 的 runs）
    image_runs = []
    for child in list(p_elem):
        # w:r 直接子元素
        if child.tag == qn('w:r'):
            if child.find('.//' + qn('w:drawing')) is not None:
                image_runs.append(child)
        # mc:AlternateContent 有时包裹图片
        elif 'AlternateContent' in child.tag:
            image_runs.append(child)

    print(f'  找到 {len(image_runs)} 个图片运行(run)元素')

    if image_runs:
        # 创建新的空段落，并将图片 run 移入
        new_p = OxmlElement('w:p')

        # 尝试复制原段落的段落属性（pPr），去掉文字相关保留图片段落格式
        pPr_orig = p_elem.find(qn('w:pPr'))
        if pPr_orig is not None:
            new_pPr = deepcopy(pPr_orig)
            new_p.insert(0, new_pPr)

        for img_run in image_runs:
            # 从原段落移除，加入新段落
            p_elem.remove(img_run)
            new_p.append(img_run)

        # 新段落插入到 fig6_para 之后（即紧接正文，在图题P120之前）
        p_elem.addnext(new_p)

        # 验证：原段落现在只含文字（无 blip）
        remaining_blips = p_elem.findall('.//' + qn('a:blip'))
        new_blips = new_p.findall('.//' + qn('a:blip'))
        print(f'  修复后：原段落 blip 数={len(remaining_blips)}（应为0），新段落 blip 数={len(new_blips)}（应≥1）')
        if len(remaining_blips) == 0 and len(new_blips) >= 1:
            print('  ✓ 图片成功提取为独立段落')
        else:
            print('  WARNING: 结果不符合预期，请手动检查')
    else:
        print('  ERROR: 段落中未找到 w:r/w:drawing 或 AlternateContent 图片元素')
        # 打印该段落的所有子元素标签，协助调试
        for child in p_elem:
            print(f'    child tag: {child.tag}')

# ────────────────────────────────────────────────
# FIX 2: 修复图2标题错别字
# ────────────────────────────────────────────────
print('\n=== FIX 2: 修复图2标题错别字 ===')
fixed_typo = False
for p in doc.paragraphs:
    if '1999-025' in p.text:
        for run in p.runs:
            if '1999-025' in run.text:
                old = run.text
                run.text = run.text.replace('1999-025', '1999-2025')
                print(f'  已修复："{old[:50]}" → "{run.text[:50]}"')
                fixed_typo = True
if not fixed_typo:
    print('  未找到 "1999-025" 错别字（可能已修复）')

# ────────────────────────────────────────────────
# FIX 3: 统一表4标题格式 "表4" → "表 4"
# ────────────────────────────────────────────────
print('\n=== FIX 3: 统一表4标题格式 ===')
fixed_table4 = False
for p in doc.paragraphs:
    text = p.text
    # 仅修改作为表格标题的段落（以"表4"开头）
    if text.lstrip().startswith('表4'):
        for run in p.runs:
            if '表4' in run.text:
                run.text = run.text.replace('表4', '表 4', 1)
                print(f'  已修复：表4 → 表 4，段落内容：{p.text[:60]}')
                fixed_table4 = True
                break
if not fixed_table4:
    print('  未找到以"表4"开头的段落（可能已修复或未匹配）')

# ────────────────────────────────────────────────
# 保存
# ────────────────────────────────────────────────
doc.save(OUTPUT)
print(f'\n已保存：{OUTPUT}')

# ────────────────────────────────────────────────
# 验证：输出所有图片段落的位置与上下文
# ────────────────────────────────────────────────
print('\n=== 验证：图片段落位置 ===')
doc_v = Document(OUTPUT)
all_p = doc_v.paragraphs
for i, p in enumerate(all_p):
    blips = p._p.findall('.//' + qn('a:blip'))
    if blips:
        before = all_p[i-1].text[:50] if i > 0 else ''
        after  = all_p[i+1].text[:60] if i < len(all_p)-1 else ''
        status = '✓ 独立空段' if not p.text.strip() else '❌ 含正文文字!'
        print(f'  P{i:03d} [IMG×{len(blips)}] {status}')
        print(f'    前一段：{before}')
        print(f'    后一段：{after}')
        print()
