"""
fix_images.py - 修复图1/图2图片替换
"""
import os
from docx import Document
from docx.oxml.ns import qn

DOC_PATH = r'd:\Projects\Reward\report_final_v5.docx'
FIG1_PATH = r'd:\Projects\Reward\fig1_wos_annual_trend.png'
FIG2_PATH = r'd:\Projects\Reward\fig2_wos_keywords.png'

doc = Document(DOC_PATH)
all_paras = doc.paragraphs

print('=== 扫描含图片的段落 ===')
image_paras = []
for i, para in enumerate(all_paras):
    blips = para._p.findall('.//' + qn('a:blip'))
    if blips:
        # 获取上下文
        ctx = ' '.join(all_paras[j].text for j in range(max(0,i-5), min(len(all_paras),i+8)))
        image_paras.append((i, blips, ctx))
        print(f'  Para {i}: {len(blips)} image(s)')
        print(f'    Context: {ctx[:120]}')

print(f'\n共找到 {len(image_paras)} 个含图片段落')

# 识别 fig1/fig2
fig1_para = None
fig2_para = None
for (i, blips, ctx) in image_paras:
    ctx_lower = ctx.lower()
    has_annual = ('annual' in ctx_lower or '年趋势' in ctx or '年发文量' in ctx or 
                  '年际变化' in ctx or 'fig. 1' in ctx_lower or '图1' in ctx or
                  '1999–2025' in ctx or '1999-2025' in ctx)
    has_kw = ('keyword' in ctx_lower or '关键词' in ctx or 'word cloud' in ctx_lower or
              '词云' in ctx or 'fig. 2' in ctx_lower or '图2' in ctx)
    print(f'  Para {i}: annual={has_annual}, keyword={has_kw}')
    if has_annual and not has_kw and fig1_para is None:
        fig1_para = (i, blips)
        print(f'    → 识别为 fig1')
    elif has_kw and fig2_para is None:
        fig2_para = (i, blips)
        print(f'    → 识别为 fig2')

# 替换
def replace_blips(blips, img_path):
    for blip in blips:
        rEmbed = blip.get(qn('r:embed'))
        if rEmbed:
            old_part = doc.part.related_parts.get(rEmbed)
            if old_part:
                with open(img_path, 'rb') as f:
                    old_part._blob = f.read()
                print(f'  ✓ 替换成功: {os.path.basename(img_path)}')
            else:
                print(f'  ✗ 找不到关联图片部分: {rEmbed}')

print('\n=== 替换图片 ===')
if fig1_para:
    replace_blips(fig1_para[1], FIG1_PATH)
else:
    print('  ⚠ 未找到 fig1 段落，尝试第一张图片...')
    if image_paras:
        replace_blips(image_paras[0][1], FIG1_PATH)

if fig2_para:
    replace_blips(fig2_para[1], FIG2_PATH)
else:
    print('  ⚠ 未找到 fig2 段落，尝试第二张图片...')
    if len(image_paras) > 1:
        replace_blips(image_paras[1][1], FIG2_PATH)

doc.save(DOC_PATH)
print(f'\n✓ 文档已保存: {DOC_PATH}')
