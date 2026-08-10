"""
fix_text_issues.py — 修复 v8 中的剩余文字问题
1. 图2标题错别字 run[4] "025" → "2025"
2. 表4标题格式  run[0] "表" → "表 "
"""
from docx import Document
from docx.oxml.ns import qn

PATH = r'd:\Projects\Reward\report_final_v8.docx'
doc = Document(PATH)

# ─── FIX A：图2标题错别字 ───
p = doc.paragraphs[62]
print(f'图2标题（修复前）：{p.text[:80]}')
assert p.runs[4].text == '025', f"预期 run[4]='025'，实际='{p.runs[4].text}'"
p.runs[4].text = '2025'
print(f'图2标题（修复后）：{p.text[:80]}')

# ─── FIX B：表4标题格式 ───
p4 = doc.paragraphs[81]
print(f'\n表4标题（修复前）：{p4.text[:80]}')
assert p4.runs[0].text == '表', f"预期 run[0]='表'，实际='{p4.runs[0].text}'"
p4.runs[0].text = '表 '
print(f'表4标题（修复后）：{p4.text[:80]}')

doc.save(PATH)
print(f'\n已保存：{PATH}')

# ─── 最终验证 ───
print('\n=== 最终验证 ===')
doc_v = Document(PATH)
# 验证图2
for p in doc_v.paragraphs:
    if '关键词词云' in p.text and ('图 2' in p.text or '图2' in p.text):
        print(f'图2标题：{p.text[:80]}')
# 验证表4
for p in doc_v.paragraphs:
    if p.text.strip().startswith('表'):
        if 'SOC密度' in p.text or 'CCL' in p.text:
            print(f'表4标题：{p.text[:80]}')
# 图片位置
all_p = doc_v.paragraphs
print('\n图片段落汇总：')
for i, p in enumerate(all_p):
    blips = p._p.findall('.//' + qn('a:blip'))
    if blips:
        before_text = all_p[i-1].text[:40] if i > 0 else ''
        after_text  = all_p[i+1].text[:50] if i < len(all_p)-1 else ''
        status = '✓' if not p.text.strip() else '❌(含文字)'
        print(f'  P{i:03d} [IMG] {status} | 后: {after_text[:40]}')
