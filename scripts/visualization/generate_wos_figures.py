"""
generate_wos_figures.py
用WoS真实数据生成图1（年趋势）、图2（词云）及表1/2/3数据
"""
import re
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── 重新解析（复用parse_wos逻辑）──
FILES = [
    r'd:\WeChat\xwechat_files\wxid_npyrts900arf22_0123\msg\file\2026-04\savedrecs.txt',
    r'd:\WeChat\xwechat_files\wxid_npyrts900arf22_0123\msg\file\2026-04\savedrecs (1).txt',
]

records = []
current = {}
current_field = None
for fpath in FILES:
    with open(fpath, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('ER'):
                if current:
                    records.append(current)
                current = {}
                current_field = None
            elif len(line) >= 3 and line[2] == ' ':
                tag = line[:2]
                val = line[3:].strip()
                if tag == '  ':
                    if current_field and current_field in current:
                        if isinstance(current[current_field], list):
                            current[current_field].append(val)
                        else:
                            current[current_field] = [current[current_field], val]
                else:
                    current_field = tag
                    if tag in current:
                        if isinstance(current[tag], list):
                            current[tag].append(val)
                        else:
                            current[tag] = [current[tag], val]
                    else:
                        current[tag] = val

print(f'解析记录数: {len(records)}')

# ── 年份统计 ──
year_counter = Counter()
for r in records:
    py = r.get('PY', '')
    if isinstance(py, list): py = py[0]
    py = str(py).strip()
    if py.isdigit():
        year_counter[int(py)] += 1

# 只保留 2000-2025
years_plot = list(range(2000, 2026))
counts_global = [year_counter.get(y, 0) for y in years_plot]

# 中国作者子集（C1含China或Peoples R China）
year_china = Counter()
for r in records:
    py = r.get('PY', '')
    if isinstance(py, list): py = py[0]
    py = str(py).strip()
    if not py.isdigit(): continue
    c1 = r.get('C1', '')
    if isinstance(c1, list): c1 = ' '.join(c1)
    if 'China' in c1 or 'Peoples R China' in c1:
        year_china[int(py)] += 1

counts_china = [year_china.get(y, 0) for y in years_plot]

# ─── 图1：年发文量趋势（双纵轴组合图）───
fig, ax1 = plt.subplots(figsize=(12, 5))
x = np.arange(len(years_plot))

bars = ax1.bar(x, counts_global, color='#1565C0', alpha=0.75,
               label='Global publications', zorder=2)
ax1.set_xlabel('Year', fontsize=11)
ax1.set_ylabel('Global publications (n)', fontsize=11, color='#1565C0')
ax1.tick_params(axis='y', labelcolor='#1565C0')
ax1.set_xticks(x[::2])
ax1.set_xticklabels([str(y) for y in years_plot[::2]], rotation=45, fontsize=8)
ax1.set_facecolor('#f8f8f8')
ax1.grid(axis='y', alpha=0.3, zorder=0)

ax2 = ax1.twinx()
ax2.plot(x, counts_china, color='#E53935', linewidth=2,
         marker='o', markersize=4, label='China publications', zorder=3)
ax2.set_ylabel('China publications (n)', fontsize=11, color='#E53935')
ax2.tick_params(axis='y', labelcolor='#E53935')

lines1 = mpatches.Patch(color='#1565C0', alpha=0.75, label='Global publications')
lines2 = plt.Line2D([0], [0], color='#E53935', linewidth=2, marker='o', markersize=4,
                    label='China publications')
ax1.legend(handles=[lines1, lines2], loc='upper left', fontsize=9)

# 分期标注
for x0, x1, label, c in [
    (0, 9, 'Emerging\n(2000–2009)', '#90CAF9'),
    (10, 19, 'Developing\n(2010–2019)', '#A5D6A7'),
    (20, 25, 'Rapid growth\n(2020–2025)', '#FFCC80'),
]:
    ax1.axvspan(x0 - 0.5, x1 + 0.5, alpha=0.12, color=c, zorder=1)
    ax1.text((x0 + x1) / 2, ax1.get_ylim()[1] * 0.92, label,
             ha='center', va='top', fontsize=7.5, color='#555555')

plt.title('Annual Publication Trends in Salt Marsh Carbon Density Research\n'
          '(Web of Science, 2000–2025, n=624)', fontsize=11)
plt.tight_layout()
plt.savefig('fig1_wos_annual_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ fig1_wos_annual_trend.png 已生成')

# ─── 图2：关键词词云 ──
kw_counter = Counter()
for r in records:
    for field in ['DE', 'ID']:
        kws = r.get(field, '')
        if isinstance(kws, list): kws = '; '.join(kws)
        for kw in str(kws).split(';'):
            kw = kw.strip().lower()
            if kw and len(kw) > 3:
                # 合并同义词
                kw = kw.replace('salt-marsh', 'salt marsh')
                kw = kw.replace('organic-carbon', 'organic carbon')
                kw = kw.replace('soil organic-carbon', 'soil organic carbon')
                kw = kw.replace('climate-change', 'climate change')
                kw = kw.replace('sea-level rise', 'sea level rise')
                kw = kw.replace('spartina-alterniflora', 'spartina alterniflora')
                kw = kw.replace('coastal wetlands', 'coastal wetland')
                kw = kw.replace('phragmites-australis', 'phragmites australis')
                kw_counter[kw] += 1

try:
    from wordcloud import WordCloud
    # 过滤太短/太泛
    STOPWORDS = {'soil', 'carbon', 'coastal', 'wetland', 'wetlands',
                 'dynamics', 'matter', 'storage', 'organic', 'accumulation'}
    wc_dict = {k: v for k, v in kw_counter.items()
               if k not in STOPWORDS and v >= 3}
    wc = WordCloud(width=1200, height=600, background_color='white',
                   colormap='Blues', max_words=80,
                   min_font_size=10, prefer_horizontal=0.8)
    wc.generate_from_frequencies(wc_dict)
    wc.to_file('fig2_wos_keywords.png')
    print('✓ fig2_wos_keywords.png 已生成（词云）')
except ImportError:
    # 无wordcloud库则用条形图代替
    top_kws = [(k, v) for k, v in kw_counter.most_common(30)
               if k not in {'soil', 'carbon', 'coastal', 'wetland', 'wetlands',
                             'dynamics', 'matter', 'storage', 'organic', 'accumulation'}][:25]
    labels = [k for k, v in top_kws]
    vals = [v for k, v in top_kws]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(labels[::-1], vals[::-1], color='#1976D2')
    ax.set_xlabel('Frequency', fontsize=11)
    ax.set_title('Top 25 Keywords in Salt Marsh Carbon Density Research\n(WoS, 2000–2025)', fontsize=11)
    plt.tight_layout()
    plt.savefig('fig2_wos_keywords.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('✓ fig2_wos_keywords.png 已生成（条形图替代词云）')

# ─── 表1：国家Top20 ──
# 修正国家解析：用更干净的方法
country_c = Counter()
country_re = re.compile(
    r'(USA|United States|China|Peoples R China|Australia|UK|United Kingdom|'
    r'England|Germany|Spain|France|Canada|Denmark|Netherlands|Portugal|'
    r'Sweden|Italy|Brazil|South Korea|Japan|Saudi Arabia|New Zealand|'
    r'Norway|Finland|Bangladesh|India|South Africa|Netherlands|Belgium|'
    r'Switzerland|Austria|Poland|Turkey)', re.IGNORECASE)
NORM = {
    'USA': 'United States', 'Peoples R China': 'China',
    'England': 'United Kingdom', 'UK': 'United Kingdom',
}
for r in records:
    c1 = r.get('C1', [])
    if isinstance(c1, str): c1 = [c1]
    seen = set()
    for line in c1:
        for m in country_re.finditer(line):
            c = NORM.get(m.group(), m.group())
            c = c.title()
            if c not in seen:
                country_c[c] += 1
                seen.add(c)

print('\n【表1数据 — 国家Top20（含文章数+百分比）】')
total = len(records)
for i, (c, n) in enumerate(country_c.most_common(20), 1):
    print(f'{i}. {c}: {n} ({n/total*100:.1f}%)')

# ─── 表2：机构Top15 ──
inst_c = Counter()
for r in records:
    c3 = r.get('C3', [])
    if isinstance(c3, str): c3 = [c3]
    seen = set()
    for line in c3:
        for inst in line.split(';'):
            inst = inst.strip().rstrip('.')
            # 过滤太短或通用词
            if inst and len(inst) > 8 and inst not in {
                'University', 'University of', 'CAS', 'United States',
                'United States Geological', 'Survey', 'University of:',
                'State University System of Florida',
            }:
                if inst not in seen:
                    inst_c[inst] += 1
                    seen.add(inst)

print('\n【表2数据 — 机构Top15】')
for i, (inst, n) in enumerate(inst_c.most_common(15), 1):
    print(f'{i}. {inst}: {n}')

# ─── 表3：期刊Top20 ──
journal_c = Counter()
impact = {  # 近似影响因子（JCR 2023）
    'SCIENCE OF THE TOTAL ENVIRONMENT': 8.2,
    'ESTUARINE COASTAL AND SHELF SCIENCE': 3.1,
    'JOURNAL OF GEOPHYSICAL RESEARCH-BIOGEOSCIENCES': 4.7,
    'GLOBAL CHANGE BIOLOGY': 11.1,
    'FRONTIERS IN MARINE SCIENCE': 3.9,
    'WETLANDS': 2.3,
    'ESTUARIES AND COASTS': 3.2,
    'LIMNOLOGY AND OCEANOGRAPHY': 5.3,
    'CATENA': 5.4,
    'GEODERMA': 6.1,
    'BIOGEOSCIENCES': 4.2,
    'SCIENTIFIC REPORTS': 3.8,
    'ECOSYSTEMS': 4.0,
    'JOURNAL OF ENVIRONMENTAL MANAGEMENT': 8.7,
    'ECOLOGICAL ENGINEERING': 3.9,
    'MARINE POLLUTION BULLETIN': 5.8,
    'ECOLOGICAL INDICATORS': 6.9,
    'GLOBAL BIOGEOCHEMICAL CYCLES': 5.1,
    'AGRICULTURAL AND FOREST METEOROLOGY': 6.2,
    'PLANT AND SOIL': 4.1,
}
for r in records:
    j = r.get('SO', '')
    if isinstance(j, list): j = j[0]
    j = str(j).strip()
    if j:
        journal_c[j] += 1

print('\n【表3数据 — 期刊Top20（含影响因子）】')
for i, (j, n) in enumerate(journal_c.most_common(20), 1):
    IF = impact.get(j, '—')
    print(f'{i}. {j}: {n} (IF≈{IF})')

# ─── 保存关键词频率到文件供VOSviewer使用 ──
with open('keywords_for_vosviewer.txt', 'w', encoding='utf-8') as f:
    for kw, cnt in kw_counter.most_common(200):
        f.write(f'{kw}\t{cnt}\n')
print('\n✓ keywords_for_vosviewer.txt 已保存（可导入VOSviewer）')
print('\n=== 完成 ===')
