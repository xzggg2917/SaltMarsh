"""
apply_all_fixes.py
==================
按用户要求对 report_final_v5.docx 实施全部修正，输出 report_final_v6.docx

必须修正（3项）：
  Fix1  1.1节检索起始年份 2000→1999
  Fix2  表1加注"含国际合作论文，存在重复计数"
  Fix3  2.2.1节RFE矛盾段落改为说明性描述

建议修正（5项）：
  Opt1  CCL v1.0.0 → CCL v1.5.0（全文）
  Opt2  3.4节"偏依赖分析" → "SHAP依赖分析"（P099/P100）
  Opt3  3.4节"（图7）" → "（见图6 SHAP散点图中MAT与经度的颜色渐变）"
  Opt4  P053 KNN插补细节补全
  Opt5  "零至一百厘米" → "0–100 cm"（统一格式）

附带修正：
  Ext1  P030：STOTEN"46篇"→"45篇"
  Ext2  P010："偏依赖图"→"SHAP依赖图"
"""
import re, copy
from docx import Document
from docx.shared import Pt

SRC = r'd:\Projects\Reward\report_final_v5.docx'
DST = r'd:\Projects\Reward\report_final_v6.docx'

doc = Document(SRC)

# ─────────────────────────────────────────────────────────────
# 工具：替换段落内文本（处理跨run情况）
# ─────────────────────────────────────────────────────────────
def replace_in_para(para, old, new):
    """先尝试单run替换；若失败则合并全文后在第一个run放置替换结果"""
    if old not in para.text:
        return False
    # 单run
    for run in para.runs:
        if old in run.text:
            run.text = run.text.replace(old, new)
            return True
    # 跨run：把所有run的文本拼起来替换，第一个run承接结果，后续清空
    full = ''.join(r.text for r in para.runs)
    if old not in full:
        return False
    replaced = full.replace(old, new, 1)
    # 找出从哪个run开始有重叠
    pos = 0
    for run in para.runs:
        old_len = len(run.text)
        if pos + old_len <= len(replaced):
            run.text = replaced[pos:pos + old_len]
        elif pos < len(replaced):
            run.text = replaced[pos:]
        else:
            run.text = ''
        pos += old_len
    return True

def replace_whole_para(para, new_text):
    """把段落所有run内容替换为new_text（保留第一个run的格式）"""
    if not para.runs:
        para.add_run(new_text)
        return
    first_run = para.runs[0]
    first_run.text = new_text
    for run in para.runs[1:]:
        run.text = ''

def apply_replacement_everywhere(old, new, label=''):
    """在所有段落和表格单元格中替换文本"""
    count = 0
    for para in doc.paragraphs:
        if replace_in_para(para, old, new):
            count += 1
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    if replace_in_para(para, old, new):
                        count += 1
    if label:
        print(f'  [{label}] 替换 {count} 处: {old[:40]!r} → {new[:40]!r}')
    return count

# ══════════════════════════════════════════════════════════════
# Fix 1: 1.1节起始年份 2000→1999
# ══════════════════════════════════════════════════════════════
print('\n=== Fix 1: 1.1节起始年份 ===')
apply_replacement_everywhere(
    '时间跨度设定为2000年1月1日至2025年12月31日',
    '时间跨度设定为1999年1月1日至2025年12月31日',
    'Fix1'
)

# ══════════════════════════════════════════════════════════════
# Fix 2: 表1标题加注
# ══════════════════════════════════════════════════════════════
print('\n=== Fix 2: 表1标题加注 ===')
NOTE = '注：各国发文量统计含国际合作论文，同一论文可归属于多个国家，故各国发文量之和大于总论文数587。'
for para in doc.paragraphs:
    if '表1' in para.text and '1999–2025' in para.text and '国家/地区' in para.text:
        if NOTE not in para.text:
            # 在表1标题段落末尾追加注释（新行）
            # 查找最后一个run并在其后追加
            if para.runs:
                last_run = para.runs[-1]
                last_run.text = last_run.text.rstrip() + '\n' + NOTE
                print(f'  [Fix2] 表1注释已追加')
            break

# ══════════════════════════════════════════════════════════════
# Fix 3: 2.2.1节 RFE矛盾段落
# ══════════════════════════════════════════════════════════════
print('\n=== Fix 3: RFE矛盾段落 ===')
RFE_OLD = ('为降低数据冗余、简化模型复杂度并提升可解释性，本研究采用递归特征消除结合随机森林特征重要性的策略进行特征筛选。'
           'RFE算法通过迭代剔除重要性最低的特征来搜索最优特征子集，最终保留的特征数量由五折交叉验证的结果决定。'
           'Yang等（2025）的研究表明，基于RFE特征筛选的随机森林模型预测精度优于全特征模型，本研究采纳这一已被验证的方法论经验。')
RFE_NEW  = ('本研究原计划采用递归特征消除（RFE）结合随机森林特征重要性进行特征筛选，但初步建模结果显示，6项候选特征（纬度、经度、MAT、MAP、pH与黏粒含量）的SHAP均值均大于3.9，'
            '对模型预测均具有实质性贡献，故保留全部特征，无需执行RFE降维。Yang等（2025）的研究表明，基于RFE特征筛选的随机森林模型预测精度优于全特征模型；'
            '本研究结果亦与之印证：当6项特征均具有不可忽略的贡献时，保留全部特征同样可获得优良的预测精度（R²=0.729，RMSE=47.6 Mg C ha⁻¹）。')

for para in doc.paragraphs:
    if '递归特征消除结合随机森林特征重要性的策略进行特征筛选' in para.text:
        replace_whole_para(para, RFE_NEW)
        print('  [Fix3] RFE段落已替换')
        break

# ══════════════════════════════════════════════════════════════
# Opt 1: CCL v1.0.0 → CCL v1.5.0（全文）
# ══════════════════════════════════════════════════════════════
print('\n=== Opt 1: CCL版本号 ===')
apply_replacement_everywhere('CCL v1.0.0', 'CCL v1.5.0', 'Opt1a')
apply_replacement_everywhere('（CCL v1.0.0，', '（CCL v1.5.0，', 'Opt1b')
apply_replacement_everywhere('CCL v1.0.0）', 'CCL v1.5.0）', 'Opt1c')

# ══════════════════════════════════════════════════════════════
# Opt 2: "偏依赖分析" → "SHAP依赖分析"（3.4节）
# ══════════════════════════════════════════════════════════════
print('\n=== Opt 2: 偏依赖分析→SHAP依赖分析 ===')

# P099: 整段替换（含PD相关描述）
P099_OLD = ('基于模型内部的偏依赖分析揭示了土壤pH对土壤有机碳密度的非线性响应特征，在pH 6.5–7.5近中性区间预测碳密度最高，极端pH（<6.0或>8.0）时碳密度显著降低。'
            '由于本研究实际模型仅包含纬度、经度、MAT、MAP、pH与黏粒含量六项变量，各因子的完整非线性响应形态通过SHAP值的分布散点图（图6）直观呈现，'
            'pH为其中非线性响应最典型的因子，通过偏依赖分析（Partial Dependence, PD）识别了其阈值响应特征。')
P099_NEW  = ('基于SHAP值依赖分析揭示了土壤pH对土壤有机碳密度的非线性响应特征，在pH 6.5–7.5近中性区间预测碳密度最高，极端pH（<6.0或>8.0）时碳密度显著降低。'
             '本研究各因子的完整非线性响应形态通过SHAP值的分布散点图（图6）直观呈现，'
             'pH为其中非线性响应最典型的因子，通过SHAP依赖分析识别了其阈值响应特征。')

# P100: 整段替换
P100_OLD = ('偏依赖分析显示，土壤pH在近中性区间（6.5–7.5）对应最高预测碳密度；当pH低于6.0（偏酸性）或高于8.0（偏碱性）时，预测碳密度均显著降低，呈现出明显的非单调响应特征。'
            '本研究SHAP分析亦显示pH是第四重要驱动因子（均值|SHAP|=9.18，Pearson r=−0.179），'
            '负向Pearson r（偏酸低pH→高SOC）与偏依赖分析的近中性峰值结果并不矛盾：'
            '线性相关主要捕捉整体趋势（低pH站点多为高碳泥炭质盐沼），而偏依赖分析揭示了在近中性pH时微生物活性最优、有机碳分解与积累达到最优平衡的局部峰值效应。')
P100_NEW  = ('SHAP依赖分析显示，土壤pH在近中性区间（6.5–7.5）对应最高预测碳密度；当pH低于6.0（偏酸性）或高于8.0（偏碱性）时，预测碳密度均显著降低，呈现出明显的非单调响应特征。'
             '本研究SHAP分析亦显示pH是第四重要驱动因子（均值|SHAP|=9.18，Pearson r=−0.179），'
             '负向Pearson r（偏酸低pH→高SOC）与SHAP依赖分析的近中性峰值结果并不矛盾：'
             '线性相关主要捕捉整体趋势（低pH站点多为高碳泥炭质盐沼），而SHAP分析揭示了在近中性pH时微生物活性最优、有机碳分解与积累达到最优平衡的局部峰值效应。')

for para in doc.paragraphs:
    if '基于模型内部的偏依赖分析揭示了土壤pH' in para.text:
        replace_whole_para(para, P099_NEW)
        print('  [Opt2] P099 偏依赖段落已替换')
        break

for para in doc.paragraphs:
    if '偏依赖分析显示，土壤pH在近中性区间' in para.text:
        replace_whole_para(para, P100_NEW)
        print('  [Opt2] P100 偏依赖段落已替换')
        break

# ══════════════════════════════════════════════════════════════
# Opt 3: 3.4节 "(图7)" 改为 "(见图6 SHAP散点图中MAT与经度的颜色渐变)"
# ══════════════════════════════════════════════════════════════
print('\n=== Opt 3: 3.4节图引用错误 ===')
apply_replacement_everywhere(
    '随机森林通过多变量交互有效捕捉了这一复杂关系（图7）',
    '随机森林通过多变量交互有效捕捉了这一复杂关系（见图6 SHAP散点图中MAT与经度的颜色渐变）',
    'Opt3'
)

# ══════════════════════════════════════════════════════════════
# Opt 4: KNN插补方法细节（P053）
# ══════════════════════════════════════════════════════════════
print('\n=== Opt 4: KNN细节补全 ===')
apply_replacement_everywhere(
    'KNN算法（k=5）基于碳含量特征进行插补',
    'KNN算法（k=5，基于标准化后的碳含量fraction_carbon、采样深度、纬度及生境类型，采用欧氏距离）进行插补',
    'Opt4'
)

# ══════════════════════════════════════════════════════════════
# Opt 5: "零至一百厘米" → "0–100 cm"
# ══════════════════════════════════════════════════════════════
print('\n=== Opt 5: 深度格式统一 ===')
apply_replacement_everywhere('零至一百厘米', '0–100 cm', 'Opt5')

# ══════════════════════════════════════════════════════════════
# Ext 1: P030 STOTEN 46篇→45篇
# ══════════════════════════════════════════════════════════════
print('\n=== Ext 1: STOTEN篇数 ===')
apply_replacement_everywhere(
    'Science of the Total Environment》（46篇',
    'Science of the Total Environment》（45篇',
    'Ext1'
)

# ══════════════════════════════════════════════════════════════
# Ext 2: P010 "偏依赖图" → "SHAP依赖图"
# ══════════════════════════════════════════════════════════════
print('\n=== Ext 2: 偏依赖图→SHAP依赖图 ===')
apply_replacement_everywhere('特征重要性图与偏依赖图识别', '特征重要性图与SHAP依赖图识别', 'Ext2')

# ══════════════════════════════════════════════════════════════
# 保存
# ══════════════════════════════════════════════════════════════
doc.save(DST)
print(f'\n✓ 已保存: {DST}')

# ─────────────────────────────────────────────────────────────
# 快速验证
# ─────────────────────────────────────────────────────────────
print('\n=== 验证 ===')
doc2 = Document(DST)
checks = [
    ('1999年1月1日', True,  '1.1节年份已修正'),
    ('2000年1月1日', False, '1.1节旧年份已清除'),
    ('含国际合作论文', True,  '表1注释已添加'),
    ('RFE降维',       True,  'Fix3 RFE说明已改'),
    ('递归特征消除结合随机森林特征重要性的策略进行特征筛选', False, 'Fix3旧文本已清除'),
    ('CCL v1.5.0', True,  '版本号已更新'),
    ('CCL v1.0.0', False, '旧版本号已清除'),
    ('SHAP依赖分析', True,  '偏依赖→SHAP已替换'),
    ('基于模型内部的偏依赖分析', False, '旧偏依赖文本已清除'),
    ('见图6 SHAP散点图', True, 'Opt3图引用已修正'),
    ('欧氏距离）进行插补', True, 'KNN细节已补全'),
    ('0–100 cm', True, '深度格式已统一'),
    ('零至一百厘米', False, '旧深度格式已清除'),
    ('Science of the Total Environment》（45篇', True, 'STOTEN篇数已修正'),
]
all_ok = True
all_texts = [p.text for p in doc2.paragraphs]
all_texts += [c.text for t in doc2.tables for r in t.rows for c in r.cells]
combined = '\n'.join(all_texts)

for keyword, should_exist, label in checks:
    found = keyword in combined
    ok = (found == should_exist)
    status = '✓' if ok else '✗'
    if not ok:
        all_ok = False
    if not ok or should_exist:
        print(f'  {status} {label}: "{keyword[:30]}" {"存在" if found else "不存在"}')

print()
print('✓ 所有验证通过' if all_ok else '✗ 存在验证失败项，请检查')
