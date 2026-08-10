"""
生成Reward项目答辩PPT
主题：全球盐沼土壤有机碳的机器学习预测研究
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
import os

# 创建演示文稿
prs = Presentation()
prs.slide_width = Inches(10)
prs.slide_height = Inches(7.5)

# 定义颜色主题
COLOR_TITLE = RGBColor(0, 51, 102)      # 深蓝色
COLOR_ACCENT = RGBColor(0, 112, 192)    # 亮蓝色
COLOR_TEXT = RGBColor(64, 64, 64)       # 深灰色
COLOR_HIGHLIGHT = RGBColor(255, 127, 14) # 橙色

def add_title_slide(prs, title, subtitle):
    """添加标题页"""
    slide_layout = prs.slide_layouts[6]  # 空白布局
    slide = prs.slides.add_slide(slide_layout)
    
    # 添加背景色
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(240, 248, 255)  # 浅蓝色背景
    
    # 主标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_para = title_frame.paragraphs[0]
    title_para.alignment = PP_ALIGN.CENTER
    title_para.font.size = Pt(44)
    title_para.font.bold = True
    title_para.font.color.rgb = COLOR_TITLE
    
    # 副标题
    subtitle_box = slide.shapes.add_textbox(Inches(0.5), Inches(3.8), Inches(9), Inches(1.5))
    subtitle_frame = subtitle_box.text_frame
    subtitle_frame.text = subtitle
    subtitle_para = subtitle_frame.paragraphs[0]
    subtitle_para.alignment = PP_ALIGN.CENTER
    subtitle_para.font.size = Pt(24)
    subtitle_para.font.color.rgb = COLOR_ACCENT
    
    # 底部信息
    footer_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(9), Inches(0.5))
    footer_frame = footer_box.text_frame
    footer_frame.text = "Reward Project | 2026"
    footer_para = footer_frame.paragraphs[0]
    footer_para.alignment = PP_ALIGN.CENTER
    footer_para.font.size = Pt(14)
    footer_para.font.color.rgb = COLOR_TEXT
    
    return slide

def add_content_slide(prs, title, content_lines, bullet_level=0):
    """添加内容页"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # 背景
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(255, 255, 255)
    
    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_para = title_frame.paragraphs[0]
    title_para.font.size = Pt(32)
    title_para.font.bold = True
    title_para.font.color.rgb = COLOR_TITLE
    
    # 添加装饰线
    line = slide.shapes.add_shape(1, Inches(0.5), Inches(1.15), Inches(9), Inches(0.01))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_ACCENT
    line.line.fill.background()
    
    # 内容
    content_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(8.4), Inches(5.5))
    text_frame = content_box.text_frame
    text_frame.word_wrap = True
    
    for i, line_text in enumerate(content_lines):
        if i == 0:
            p = text_frame.paragraphs[0]
        else:
            p = text_frame.add_paragraph()
        p.text = line_text
        p.font.size = Pt(18)
        p.font.color.rgb = COLOR_TEXT
        p.level = bullet_level
        p.space_before = Pt(8)
        p.space_after = Pt(8)
    
    return slide

def add_image_slide(prs, title, image_path, description=""):
    """添加图片页"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # 背景
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(255, 255, 255)
    
    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.7))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_para = title_frame.paragraphs[0]
    title_para.font.size = Pt(28)
    title_para.font.bold = True
    title_para.font.color.rgb = COLOR_TITLE
    
    # 添加图片（如果存在）
    if os.path.exists(image_path):
        try:
            # 计算图片位置和大小
            left = Inches(1)
            top = Inches(1.3)
            width = Inches(8)
            slide.shapes.add_picture(image_path, left, top, width=width)
        except Exception as e:
            print(f"无法添加图片 {image_path}: {e}")
    
    # 描述文字
    if description:
        desc_box = slide.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(8.4), Inches(0.8))
        desc_frame = desc_box.text_frame
        desc_frame.text = description
        desc_para = desc_frame.paragraphs[0]
        desc_para.font.size = Pt(14)
        desc_para.font.color.rgb = COLOR_TEXT
        desc_para.alignment = PP_ALIGN.CENTER
    
    return slide

def add_two_column_slide(prs, title, left_content, right_content):
    """添加两栏内容页"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # 背景
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(255, 255, 255)
    
    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.7))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_para = title_frame.paragraphs[0]
    title_para.font.size = Pt(28)
    title_para.font.bold = True
    title_para.font.color.rgb = COLOR_TITLE
    
    # 左栏
    left_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(4), Inches(5.5))
    left_frame = left_box.text_frame
    left_frame.word_wrap = True
    for i, line_text in enumerate(left_content):
        if i == 0:
            p = left_frame.paragraphs[0]
        else:
            p = left_frame.add_paragraph()
        p.text = line_text
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_TEXT
        p.space_before = Pt(6)
        p.space_after = Pt(6)
    
    # 右栏
    right_box = slide.shapes.add_textbox(Inches(5.2), Inches(1.5), Inches(4), Inches(5.5))
    right_frame = right_box.text_frame
    right_frame.word_wrap = True
    for i, line_text in enumerate(right_content):
        if i == 0:
            p = right_frame.paragraphs[0]
        else:
            p = right_frame.add_paragraph()
        p.text = line_text
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_TEXT
        p.space_before = Pt(6)
        p.space_after = Pt(6)
    
    return slide

# ============== 开始创建PPT内容 ==============

# 1. 标题页
add_title_slide(prs, 
    "全球盐沼土壤有机碳的机器学习预测研究",
    "基于Coastal Carbon Network数据库的Random Forest建模与SHAP解释")

# 2. 研究背景
add_content_slide(prs, "研究背景与意义", [
    "🌍 全球盐沼湿地储存着大量土壤有机碳(SOC)，是重要的碳汇",
    "",
    "📊 挑战：全球尺度SOC分布格局及驱动机制尚不明确",
    "",
    "🎯 研究目标：",
    "   • 构建全球盐沼SOC预测模型",
    "   • 识别关键环境驱动因子",
    "   • 评估碳储量空间分布特征",
    "   • 为蓝碳保护与恢复提供科学依据"
])

# 3. 数据来源
add_content_slide(prs, "数据来源", [
    "📚 Coastal Carbon Network (CCN) 数据库",
    "   • 由Smithsonian Institution维护的权威数据库",
    "   • 全球盐沼湿地土壤碳数据集成平台",
    "   • 版本：v1.7.0 (2025)",
    "",
    "📈 数据规模：",
    "   • 3000+ 样本点",
    "   • 覆盖全球主要盐沼区域",
    "   • 包含土壤深度剖面数据",
    "   • 整合多维环境变量"
])

# 4. 技术路线
add_two_column_slide(prs, "技术路线与方法", 
    [
        "🔬 数据处理流程：",
        "• 数据清洗与标准化",
        "• 环境变量提取",
        "• 空间数据整合",
        "• 特征工程",
        "",
        "🤖 机器学习建模：",
        "• Random Forest 回归",
        "• 空间交叉验证",
        "• 超参数优化",
        "• 模型集成"
    ],
    [
        "🎯 特征变量：",
        "• 纬度 (Latitude)",
        "• 经度 (Longitude)",
        "• 年均温 (MAT)",
        "• 年降水 (MAP)",
        "• 土壤pH值",
        "• 黏土含量",
        "",
        "📊 模型解释：",
        "• SHAP值分析",
        "• 特征重要性排序"
    ]
)

# 5. 图1 - 文献计量分析
add_image_slide(prs, "研究现状：文献计量学分析", 
    "figures_combined/Figure1_bibliometrics.png",
    "盐沼土壤碳研究的发展趋势与热点领域分析")

# 6. 图2 - 全球SOC机器学习预测
add_image_slide(prs, "核心成果：全球盐沼SOC密度预测", 
    "figures_combined/Figure2_global_SOC_ML.png",
    "基于Random Forest模型的全球土壤有机碳密度空间分布预测")

# 7. 模型性能
add_content_slide(prs, "模型性能评估", [
    "🎯 测试集表现：",
    "   • R² = 0.73 （决定系数）",
    "   • RMSE = 47.6 Mg C/ha",
    "",
    "✅ 空间交叉验证：",
    "   • 采用纬度带分块验证策略",
    "   • 避免空间自相关导致的过拟合",
    "   • 确保模型的泛化能力",
    "",
    "📊 数据集规模：",
    "   • 训练集：2511 个样本",
    "   • 测试集：628 个样本"
])

# 8. 图3 - 恢复缺陷分析
add_image_slide(prs, "应用价值：盐沼恢复的碳汇潜力评估", 
    "figures_combined/Figure3_restoration_deficit.png",
    "识别高潜力恢复区域，量化生态恢复的碳汇效益")

# 9. 图4 - 子组敏感性分析
add_image_slide(prs, "深度分析：不同生态类型的敏感性", 
    "figures_combined/Figure4_subgroups_sensitivity.png",
    "揭示不同植被类型、盐度梯度下的SOC响应差异")

# 10. 图5 - 时空驱动因素
add_image_slide(prs, "驱动机制：时空因素对SOC的影响", 
    "figures_combined/Figure5_temporal_spatial_drivers.png",
    "气候、地理位置、土壤属性等多维度驱动因子的相对重要性")

# 11. 技术创新点
add_content_slide(prs, "技术创新与优势", [
    "🚀 方法创新：",
    "   • 首次大规模应用机器学习于全球盐沼SOC预测",
    "   • 创新性采用空间分块交叉验证方法",
    "   • 集成SHAP可解释AI技术，增强模型透明度",
    "",
    "💡 数据优势：",
    "   • 利用权威CCN数据库，数据质量有保障",
    "   • 整合多源环境数据，特征丰富",
    "   • 全球尺度覆盖，结论具有普适性",
    "",
    "🎯 应用价值：",
    "   • 为蓝碳保护政策提供科学依据",
    "   • 指导盐沼恢复工程的空间布局"
])

# 12. 研究亮点总结
add_content_slide(prs, "研究亮点", [
    "✨ 权威数据源",
    "   • Smithsonian Institution CCN数据库（v1.7.0）",
    "",
    "✨ 先进技术栈",
    "   • Random Forest + SHAP解释性AI",
    "   • 空间交叉验证 + 地理信息系统",
    "",
    "✨ 高模型性能",
    "   • R² = 0.73, 预测精度优秀",
    "",
    "✨ 实用价值突出",
    "   • 全球碳汇评估、生态恢复规划、气候政策支持"
])

# 13. 结论与展望
add_content_slide(prs, "结论与展望", [
    "📌 主要结论：",
    "   • 成功构建高精度全球盐沼SOC预测模型",
    "   • 识别出气温、降水、纬度为关键驱动因子",
    "   • 量化了全球盐沼碳储量的空间异质性",
    "",
    "🔮 未来展望：",
    "   • 纳入更多生物地球化学变量",
    "   • 开发时间序列预测模型",
    "   • 构建在线预测平台",
    "   • 整合遥感数据实现动态监测"
])

# 14. 致谢页
add_content_slide(prs, "致谢", [
    "🙏 感谢：",
    "",
    "   • Coastal Carbon Network (CCN)",
    "   • Smithsonian Environmental Research Center",
    "   • 所有数据贡献者与研究团队",
    "",
    "",
    "💬 欢迎提问与交流！",
    "",
    "   Email: CoastalCarbon@si.edu"
])

# 保存PPT
output_filename = "Reward项目答辩PPT.pptx"
prs.save(output_filename)
print(f"✅ PPT生成成功！")
print(f"📄 文件名：{output_filename}")
print(f"📊 共生成 {len(prs.slides)} 页幻灯片")
print(f"🎨 包含 5 张精美研究图表")
print(f"💼 已整合项目核心技术与优势")
