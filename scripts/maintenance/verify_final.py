from docx import Document
doc = Document('report_final.docx')
paras = list(doc.paragraphs)

deleted_markers = [
    '淹水频率的偏依赖图呈现典型的倒',
    '土壤盐度的偏依赖图呈现单峰曲线',
    '植被覆盖度的偏依赖图呈现近似',
    '【编者注】以下3.4节的淹水频率',
    '【此段关于植被类型SOC比较',
    'CCL数据库中不含植被类型字段，此段数值来自文献综述虚构数据',
]
for m in deleted_markers:
    found = any(m in p.text for p in paras)
    print(f'[删除检查] "{m[:25]}": {"⚠ 仍存在" if found else "✓ 已删除"}')

print()
fixes = [
    ('纬度带正确数字', '热带/亚热带（0–30°S，n=24）与热带北半球（0–23.5°N，n=20）站点SOC密度均值最高'),
    ('SHAP正确排序', '经度（平均|SHAP|值20.18）'),
    ('比较方向正确(低于)', '低于中国滨海盐沼的区域均值'),
    ('P139纬度格局', '热带/亚热带（0–30°S均值217.9'),
    ('P140正确SHAP', '地理因子（经度+纬度）的SHAP合计贡献达31.38'),
    ('摘要更新', '热带/亚热带（0–30°S和0–23.5°N）站点SOC密度最高'),
]
for label, marker in fixes:
    found = any(marker in p.text for p in paras)
    print(f'[修复检查] {label}: {"✓ 存在" if found else "⚠ 未找到"}')

print()
tables = doc.tables
print(f'文档表格总数: {len(tables)}')
for i, tbl in enumerate(tables):
    print(f'  Table {i+1}: {len(tbl.rows)} 行 × {len(tbl.columns)} 列, 首格="{tbl.cell(0,0).text[:20]}"')
