"""
update_tables.py — 更新 report_final_v5.docx 三张表格为新数据
"""
from docx import Document

DOC = r'd:\Projects\Reward\report_final_v5.docx'
doc = Document(DOC)
tables = doc.tables

def set_cell(row, col_idx, text):
    row.cells[col_idx].paragraphs[0].runs[0].text = str(text) if row.cells[col_idx].paragraphs[0].runs else None
    if not row.cells[col_idx].paragraphs[0].runs:
        row.cells[col_idx].paragraphs[0].add_run(str(text))
    else:
        row.cells[col_idx].paragraphs[0].runs[0].text = str(text)

# ════════════════════════════════════════════
# TABLE 1 — 国家发文量（新数据，n=587）
# ════════════════════════════════════════════
t1 = tables[0]
N = 587

new_t1_data = [
    # (排名, 中英文名, 发文量, 占比%) — 18国+其他+合计 = 20行 (rows 1-20)
    (1,  '中国（China）',                       259, 44.1),
    (2,  '美国（United States）',               219, 37.3),
    (3,  '澳大利亚（Australia）',               103, 17.5),
    (4,  '西班牙（Spain）',                      48,  8.2),
    (5,  '英国（United Kingdom）',               47,  8.0),
    (6,  '德国（Germany）',                      33,  5.6),
    (7,  '加拿大（Canada）',                     27,  4.6),
    (8,  '印度（India）',                        17,  2.9),
    (9,  '丹麦（Denmark）',                      14,  2.4),
    (10, '沙特阿拉伯（Saudi Arabia）',            14,  2.4),
    (11, '韩国（South Korea）',                  13,  2.2),
    (12, '法国（France）',                       12,  2.0),
    (13, '瑞典（Sweden）',                       11,  1.9),
    (14, '葡萄牙（Portugal）',                   11,  1.9),
    (15, '新西兰（New Zealand）',                11,  1.9),
    (16, '爱尔兰（Ireland）',                    10,  1.7),
    (17, '南非（South Africa）',                 10,  1.7),
    (18, '荷兰（Netherlands）',                  10,  1.7),
    (None, '其他国家',                           '—', '—'),
    (None, '合计',                               587, 100),
]

for ri, row_data in enumerate(new_t1_data, start=1):
    if ri >= len(t1.rows):
        break
    row = t1.rows[ri]
    rank, name, count, pct = row_data
    set_cell(row, 0, str(rank) if rank else '—')
    set_cell(row, 1, name)
    set_cell(row, 2, str(count))
    set_cell(row, 3, str(pct) if isinstance(pct, (int, float)) else pct)

print('✓ Table 1 updated')

# ════════════════════════════════════════════
# TABLE 2 — 机构发文量（新数据）
# ════════════════════════════════════════════
t2 = tables[1]

new_t2_data = [
    # (排名, 机构, 国家, 发文量)
    (1,  '中国科学院（Chinese Academy of Sciences）',          '中国',    61),
    (2,  '华东师范大学（East China Normal University）',        '中国',    47),
    (3,  '迪肯大学（Deakin University）',                      '澳大利亚',29),
    (4,  '美国内政部（US Dept. of the Interior）',             '美国',    29),
    (5,  '佛罗里达州立大学系统（State Univ. System of Florida）','美国',   29),
    (6,  '埃迪斯科文大学（Edith Cowan University）',           '澳大利亚',24),
    (7,  '佛罗里达大学（University of Florida）',              '美国',    22),
    (8,  '卧龙岗大学（University of Wollongong）',             '澳大利亚',22),
    (9,  '史密森尼环境研究中心（Smithsonian ERC）',             '美国',    21),
    (10, '昆士兰大学（University of Queensland）',             '澳大利亚',20),
    (11, '美国地质调查局（USGS）',                             '美国',    20),
    (12, '路易斯安那州立大学（Louisiana State Univ.）',        '美国',    19),
    (13, '史密森尼学会（Smithsonian Institution）',            '美国',    19),
    (14, '麦考瑞大学（Macquarie University）',                 '澳大利亚',18),
    (15, '厦门大学（Xiamen University）',                      '中国',    18),
]

for ri, row_data in enumerate(new_t2_data, start=1):
    if ri >= len(t2.rows):
        break
    row = t2.rows[ri]
    rank, inst, country, count = row_data
    set_cell(row, 0, str(rank))
    set_cell(row, 1, inst)
    set_cell(row, 2, country)
    set_cell(row, 3, str(count))

print('✓ Table 2 updated')

# ════════════════════════════════════════════
# TABLE 3 — 期刊发文量（新数据）
# ════════════════════════════════════════════
t3 = tables[2]

new_t3_data = [
    # (排名, 期刊, 发文量, IF, 学科)
    (1,  'Science of the Total Environment',               45, 8.2,  '环境科学'),
    (2,  'Estuarine Coastal and Shelf Science',            31, 3.1,  '海洋/近海生态'),
    (3,  'Journal of Geophysical Research-Biogeosciences', 23, 4.7,  '地球科学'),
    (4,  'Global Change Biology',                          22, 11.1, '全球变化生态学'),
    (5,  'Frontiers in Marine Science',                    19, 3.9,  '海洋科学'),
    (6,  'Wetlands',                                       18, 2.3,  '湿地生态'),
    (7,  'Catena',                                         15, 5.4,  '土壤与水文'),
    (8,  'Limnology and Oceanography',                     14, 5.3,  '湖沼/海洋学'),
    (9,  'Estuaries and Coasts',                           13, 3.2,  '河口海岸生态'),
    (10, 'Geoderma',                                       12, 6.1,  '土壤科学'),
    (11, 'Scientific Reports',                             10, 3.8,  '综合'),
    (12, 'Ecosystems',                                     10, 4.0,  '生态系统生态学'),
    (13, 'Ecological Engineering',                         10, 3.9,  '生态工程'),
    (14, 'Biogeosciences',                                 10, 4.2,  '生物地球化学'),
    (15, 'Ecological Indicators',                           9, 6.9,  '生态监测'),
    (16, 'Journal of Environmental Management',             9, 8.7,  '环境管理'),
    (17, 'Agricultural and Forest Meteorology',             8, 6.2,  '农林气象'),
    (18, 'Global Biogeochemical Cycles',                    7, 5.1,  '生物地球化学'),
    (19, 'Marine Pollution Bulletin',                       7, 5.8,  '海洋污染'),
    (20, 'PLOS ONE',                                        6, 3.7,  '综合'),
]

for ri, row_data in enumerate(new_t3_data, start=1):
    if ri >= len(t3.rows):
        break
    row = t3.rows[ri]
    rank, journal, count, IF, field = row_data
    set_cell(row, 0, str(rank))
    set_cell(row, 1, journal)
    set_cell(row, 2, str(count))
    set_cell(row, 3, str(IF))
    set_cell(row, 4, field)

print('✓ Table 3 updated')

doc.save(DOC)
print(f'\n✓ 文档已保存: {DOC}')

# 快速验证
doc2 = Document(DOC)
t1v = doc2.tables[0]
print(f'\n验证 Table 1 Row1: {[c.text for c in t1v.rows[1].cells]}')
print(f'验证 Table 1 合计: {[c.text for c in t1v.rows[-1].cells]}')
print(f'验证 Table 2 Row1: {[c.text for c in doc2.tables[1].rows[1].cells]}')
print(f'验证 Table 3 Row1: {[c.text for c in doc2.tables[2].rows[1].cells]}')
