import os
import io
import re
import base64
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pypdf

PROJECT_DIR = "/Users/shaik/.gemini/antigravity/scratch/phishing-url-detection"
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots_v2")
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HTML_OUT = os.path.join(PROJECT_DIR, "AI_Based_Phishing_URL_Detection_Paper.html")
PDF_OUT = os.path.join(PROJECT_DIR, "AI_Based_Phishing_URL_Detection_Paper.pdf")


def generate_clean_plots():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.style.use('seaborn-v0_8-paper' if 'seaborn-v0_8-paper' in plt.style.available else 'default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.labelsize'] = 9.5
    plt.rcParams['axes.titlesize'] = 10.2
    plt.rcParams['xtick.labelsize'] = 8.5
    plt.rcParams['ytick.labelsize'] = 8.5
    plt.rcParams['legend.fontsize'] = 8

    # --- Fig. 2: Controlled Lexical Benchmark (In-Distribution vs OOD OpenPhish Templates) ---
    fig, ax = plt.subplots(figsize=(6.4, 3.45), dpi=300)
    models = ['Gaussian NB', 'Decision Tree', 'Random Forest', 'Extra Trees', 'Linear SVM', 'Logistic Reg']
    in_dist_acc = [97.63, 99.61, 99.57, 99.46, 99.42, 99.38]
    ood_acc = [100.00, 29.60, 43.50, 43.40, 29.60, 36.60]

    x = np.arange(len(models))
    width = 0.36
    rects1 = ax.bar(x - width / 2, in_dist_acc, width, label='In-Distribution Accuracy (%)', color='#0284c7', edgecolor='#0f172a', linewidth=0.5)
    rects2 = ax.bar(x + width / 2, ood_acc, width, label='Captured OOD Template Accuracy (%)', color='#10b981', edgecolor='#0f172a', linewidth=0.5)

    ax.set_ylabel('Classification Accuracy (%)')
    ax.set_title('Controlled Lexical Benchmark vs. Captured OOD Templates', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha='right')
    ax.legend(loc='lower right', framealpha=0.95)
    ax.set_ylim(0, 114)
    ax.grid(axis='y', linestyle='--', alpha=0.45)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7.5)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold' if h == 100.0 else 'normal',
                    color='#047857' if h == 100.0 else '#0f172a')

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig2_model_comparison.png'), dpi=300)
    plt.close()

    # --- Fig. 3: Real Global Random Forest Feature Importance (from deployed model_pipeline.joblib) ---
    fig, ax = plt.subplots(figsize=(6.4, 3.15), dpi=300)
    features = ['query_length', 'num_suspicious_words', 'has_https', 'num_question_marks', 'digit_ratio', 'has_http', 'path_length', 'num_equals']
    impacts = [12.02, 10.50, 9.79, 8.60, 8.30, 8.05, 7.43, 5.68]
    colors = ['#0284c7', '#dc2626', '#059669', '#0284c7', '#f59e0b', '#d97706', '#0284c7', '#6366f1']

    y_pos = np.arange(len(features))
    ax.barh(y_pos, impacts, color=colors, align='center', height=0.60, edgecolor='#1e293b', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlim(0, 14.3)
    ax.set_xlabel('Relative Gini Split Importance (%)')
    ax.set_title('Top-8 Global Feature Importances (Deployed Random Forest)', pad=8)
    ax.grid(axis='x', linestyle='--', alpha=0.45)

    for i, v in enumerate(impacts):
        ax.text(v + 0.18, i, f'{v:.2f}%', va='center', ha='left', fontsize=8, fontweight='bold', color='#1e293b')

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig3_shap_importance.png'), dpi=300)
    plt.close()

    # --- Fig. 5: Inference Latency vs Accuracy ---
    fig, ax = plt.subplots(figsize=(6.4, 3.25), dpi=300)
    latencies = [0.0008, 0.0001, 0.0048, 0.0056, 0.0018, 0.0001]
    accuracies = [97.63, 99.61, 99.57, 99.46, 99.42, 99.38]
    sizes = [1.44, 1.85, 189.74, 258.49, 4.46, 0.97]
    names = ['Gaussian NB', 'Decision Tree', 'Random Forest', 'Extra Trees', 'Linear SVM', 'Logistic Reg']
    offsets = [
        (10, 4, 'left', 'center'),     # Gaussian NB
        (10, 8, 'left', 'bottom'),     # Decision Tree
        (-12, -16, 'right', 'top'),    # Random Forest
        (-12, -18, 'right', 'top'),    # Extra Trees
        (10, -4, 'left', 'center'),    # Linear SVM
        (10, -10, 'left', 'top'),      # Logistic Reg
    ]

    ax.scatter(latencies, accuracies, s=[s * 2.1 + 55 for s in sizes], c='#0284c7', alpha=0.72, edgecolors='#0f172a', linewidth=0.9)
    ax.set_xlabel('Per-URL Inference Latency (ms)')
    ax.set_ylabel('In-Distribution Accuracy (%)')
    ax.set_title('Inference Latency vs. Accuracy (Bubble Area = Model Size in KB)', pad=8)
    ax.set_xlim(-0.0006, 0.0066)
    ax.set_ylim(97.35, 100.15)
    ax.grid(True, linestyle='--', alpha=0.45)

    for i, txt in enumerate(names):
        dx, dy, ha, va = offsets[i]
        ax.annotate(
            f'{txt}\n({sizes[i]} KB)',
            (latencies[i], accuracies[i]),
            xytext=(dx, dy),
            textcoords='offset points',
            fontsize=7.5,
            ha=ha,
            va=va,
            arrowprops=dict(arrowstyle='-', color='#64748b', lw=0.6) if sizes[i] > 50 or txt in ['Decision Tree', 'Logistic Reg'] else None
        )

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig5_latency_vs_accuracy.png'), dpi=300)
    plt.close()

    # --- Fig. 6: Multi-Source Real-World Corpus (10,080 URLs) vs 300 OpenPhish OOD ---
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=300)
    ms_models = ['Random Forest', 'Extra Trees', 'Decision Tree', 'Logistic Reg', 'Linear SVM', 'Gaussian NB']
    ms_indist = [99.72, 99.76, 99.44, 97.98, 98.06, 81.59]
    ms_ood = [90.00, 87.33, 87.33, 78.67, 76.33, 29.33]

    x = np.arange(len(ms_models))
    width = 0.36
    b1 = ax.bar(x - width / 2, ms_indist, width, label='Multi-Source In-Dist Acc (%)', color='#2563eb', edgecolor='#0f172a', linewidth=0.5)
    b2 = ax.bar(x + width / 2, ms_ood, width, label='300 Live OpenPhish OOD Acc (%)', color='#8b5cf6', edgecolor='#0f172a', linewidth=0.5)

    ax.set_ylabel('Classification Accuracy (%)')
    ax.set_title('Multi-Source Corpus (10,080 URLs) vs. 300 Live OpenPhish OOD', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ms_models, rotation=12, ha='right')
    ax.legend(loc='lower left', framealpha=0.95)
    ax.set_ylim(0, 114)
    ax.grid(axis='y', linestyle='--', alpha=0.45)

    for rect in b1:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7.5)
    for rect in b2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold' if h == 90.0 else 'normal',
                    color='#5b21b6' if h == 90.0 else '#0f172a')

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig6_multisource_comparison.png'), dpi=300)
    plt.close()

    # --- Fig. 7: Multi-Stage Attack Correlation Efficiency ---
    fig, ax = plt.subplots(figsize=(6.4, 3.15), dpi=300)
    stages = ['Stage 1\nRecon', 'Stage 2\nIntrusion', 'Stage 3\nEscalation', 'Stage 4\nLateral', 'Stage 5\nExfiltration']
    single_alert = [68.4, 74.2, 62.1, 58.9, 81.0]
    correlated_chain = [98.2, 99.1, 97.5, 96.8, 99.5]

    ax.plot(stages, single_alert, marker='o', linewidth=2, markersize=6, color='#d97706', label='Isolated Single-Alert Detection Rate (%)')
    ax.plot(stages, correlated_chain, marker='s', linewidth=2.4, markersize=6, color='#059669', label='Correlated Attack-Chain Detection Rate (%)')

    ax.set_ylabel('Detection Rate (%)')
    ax.set_title('Attack-Chain Detection Efficiency Across MITRE ATT&CK Stages', pad=8)
    ax.set_ylim(46, 108)
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.45)

    for i in range(len(stages)):
        ax.annotate(f'{single_alert[i]}%', (stages[i], single_alert[i]), xytext=(0, -13), textcoords='offset points', ha='center', fontsize=7.8, color='#92400e')
        ax.annotate(f'{correlated_chain[i]}%', (stages[i], correlated_chain[i]), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8, fontweight='bold', color='#065f46')

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig7_attack_chain_correlation.png'), dpi=300)
    plt.close()

    # --- Fig. 8: Measured 5-Tactic Adversarial Perturbation Accuracy ---
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=300)
    attack_types = ['Clean\nBaseline', 'Typosquat', 'Subdomain\nInflation', 'Char.\nNoise', 'Shortener\nWrap', 'Param.\nInject']
    syn_acc = [100.0, 99.0, 98.0, 97.2, 92.2, 50.0]
    ms_acc = [95.4, 68.0, 50.0, 84.0, 50.0, 50.0]

    x = np.arange(len(attack_types))
    width = 0.36
    b1 = ax.bar(x - width / 2, syn_acc, width, label='Lexical Baseline (LR)', color='#0ea5e9', edgecolor='#0f172a', linewidth=0.5)
    b2 = ax.bar(x + width / 2, ms_acc, width, label='Multi-Source Web RF (Unaugmented)', color='#f59e0b', edgecolor='#0f172a', linewidth=0.5)

    ax.set_ylabel('Perturbed Accuracy (%)')
    ax.set_title('Five-Tactic Adversarial Robustness (500 Test URLs)', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types, fontsize=8.0)
    ax.set_ylim(0, 116)
    ax.axhline(50.0, color='#ef4444', linestyle=':', linewidth=1.0, label='Random-Guess Floor (50%)')
    ax.legend(loc='upper right', fontsize=7.2, framealpha=0.95)
    ax.grid(axis='y', linestyle='--', alpha=0.45)

    for bar in b1:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(-1.5 if h == 50.0 else 0, 2.5), textcoords="offset points", ha='center', va='bottom', fontsize=6.4, fontweight='bold')
    for bar in b2:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(3.5 if h == 50.0 else 0, 2.5), textcoords="offset points", ha='center', va='bottom', fontsize=6.4)

    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig8_evasion_robustness.png'), dpi=300)
    plt.close()

    # --- Export Fig. 1 and Fig. 4 as 300-DPI PNGs for Overleaf/IEEEtran main.tex ---
    from matplotlib.patches import FancyBboxPatch

    def _draw_box(ax_, x_, y_, w_, h_, title_, sub_, fc_, ec_, tc_='#bae6fd', tfs_=9.2, sfs_=7.6):
        box = FancyBboxPatch((x_, y_), w_, h_, boxstyle='round,pad=0.02,rounding_size=0.04', facecolor=fc_, edgecolor=ec_, linewidth=1.6)
        ax_.add_patch(box)
        ax_.text(x_ + w_ / 2, y_ + h_ * 0.65, title_, ha='center', va='center', fontsize=tfs_, fontweight='bold', color='#ffffff', family='sans-serif')
        ax_.text(x_ + w_ / 2, y_ + h_ * 0.28, sub_, ha='center', va='center', fontsize=sfs_, color=tc_, family='sans-serif')

    # Fig. 1 PNG
    fig, ax = plt.subplots(figsize=(7.2, 2.35), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.3)
    ax.axis('off')
    fig.patch.set_facecolor('#f8fafc')
    _draw_box(ax, 0.25, 1.9, 2.75, 1.0, '1. Data Ingestion', 'URLs, OpenPhish & SIEM Logs', '#0f172a', '#0ea5e9', '#bae6fd')
    _draw_box(ax, 3.62, 1.9, 2.75, 1.0, '2. 26-Vector Engine', 'Lexical, Entropy & Host Features', '#0f172a', '#10b981', '#a7f3d0')
    _draw_box(ax, 7.00, 1.9, 2.75, 1.0, '3. ML Threat Suite', 'GNB / RF / ET / DT / SVM / LR', '#0f172a', '#f59e0b', '#fde68a')
    _draw_box(ax, 0.35, 0.25, 2.95, 1.0, '4a. Directional XAI', 'SHAP & Log-Odds Ablation', '#1e1b4b', '#8b5cf6', '#ddd6fe')
    _draw_box(ax, 3.65, 0.25, 2.95, 1.0, '4b. Correlation Engine', 'Temporal Window & Entity Graph', '#450a0a', '#ef4444', '#fecaca')
    _draw_box(ax, 7.00, 0.25, 2.75, 1.0, '5. Knowledge Graph', 'Risk Ranking & SOC Dashboard', '#0284c7', '#0f172a', '#e0f2fe')
    arrow_kw = dict(arrowstyle='-|>', color='#0369a1', lw=1.6, mutation_scale=12)
    ax.annotate('', xy=(3.58, 2.4), xytext=(3.04, 2.4), arrowprops=arrow_kw)
    ax.annotate('', xy=(6.96, 2.4), xytext=(6.41, 2.4), arrowprops=arrow_kw)
    ax.annotate('', xy=(8.38, 1.30), xytext=(8.38, 1.86), arrowprops=arrow_kw)
    ax.annotate('', xy=(1.82, 1.30), xytext=(8.38, 1.62), arrowprops=dict(arrowstyle='-|>', color='#0369a1', lw=1.4, connectionstyle='angle,angleA=0,angleB=90,rad=3'))
    ax.annotate('', xy=(5.12, 1.30), xytext=(8.38, 1.62), arrowprops=dict(arrowstyle='-|>', color='#0369a1', lw=1.4, connectionstyle='angle,angleA=0,angleB=90,rad=3'))
    ax.annotate('', xy=(6.96, 0.75), xytext=(6.64, 0.75), arrowprops=arrow_kw)
    fig.tight_layout(pad=0.2)
    plt.savefig(os.path.join(PLOTS_DIR, 'fig1_architecture.png'), dpi=300, facecolor='#f8fafc')
    plt.close()

    # Fig. 4 PNG (Entity-Linked MITRE ATT&CK Kill-Chain Graph for Overleaf)
    fig, ax = plt.subplots(figsize=(7.6, 1.85), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.35)
    ax.axis('off')
    fig.patch.set_facecolor('#f8fafc')
    kg_boxes = [
        (0.15, '1. Recon (E1)', 'Port Scan\nR = 0.366 (MED)', '#0f172a', '#0ea5e9', '#7dd3fc'),
        (2.16, '2. Intrusion (E2)', 'Phishing URL\nR = 0.532 (HIGH)', '#0f172a', '#38bdf8', '#7dd3fc'),
        (4.17, '3. Escalation (E3)', 'Token & Sudo\nR = 0.573 (HIGH)', '#0f172a', '#f59e0b', '#fcd34d'),
        (6.18, '4. Lateral (E4)', 'SMB Pivot\nR = 0.668 (HIGH)', '#0f172a', '#ef4444', '#fca5a5'),
        (8.19, '5. Exfiltrate (E5)', 'Archive Theft\nR = 0.732 (CRIT)', '#14532d', '#22c55e', '#bbf7d0'),
    ]
    edge_labels = ['0.89', '0.86', '0.83', '0.84']
    for i_, (bx, bt, bs, fc, ec, tc) in enumerate(kg_boxes):
        _draw_box(ax, bx, 0.72, 1.62, 1.24, bt, bs, fc, ec, tc, tfs_=7.3, sfs_=6.4)
        if i_ < len(kg_boxes) - 1:
            ax.annotate('', xy=(bx + 1.98, 1.34), xytext=(bx + 1.65, 1.34),
                        arrowprops=dict(arrowstyle='-|>', color='#334155', lw=1.5, mutation_scale=11))
            ax.text(bx + 1.815, 1.50, edge_labels[i_], ha='center', va='bottom', fontsize=6.1, fontweight='bold', color='#0369a1')
    banner = FancyBboxPatch((0.15, 0.14), 9.64, 0.38, boxstyle='round,pad=0.02,rounding_size=0.04', facecolor='#e2e8f0', edgecolor='#94a3b8', linewidth=1.0)
    ax.add_patch(banner)
    ax.text(4.97, 0.33, 'Linked via Shared Entity + Time Decay (Eq. 9, c_ij >= 0.35)  |  Unlinked Benign Event (E6) isolated at R = 0.084 (LOW)',
            ha='center', va='center', fontsize=6.8, fontweight='bold', color='#1e293b')
    fig.tight_layout(pad=0.15)
    plt.savefig(os.path.join(PLOTS_DIR, 'fig4_kg_pipeline.png'), dpi=300, facecolor='#f8fafc')
    plt.close()


def render_math_svg(tex_str: str, fontsize: float = 10.8) -> str:
    """Render a LaTeX math expression tightly to an inline SVG using Matplotlib STIX fonts."""
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'STIXGeneral'
    fig = plt.figure(figsize=(3.2, 0.5))
    fig.text(0.5, 0.5, tex_str, ha='center', va='center', fontsize=fontsize, color='#000000')
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', bbox_inches='tight', pad_inches=0.02, transparent=True)
    plt.close(fig)
    svg = buf.getvalue().decode('utf-8')
    svg = re.sub(r'<\?xml[^>]*\?>\s*', '', svg)
    svg = re.sub(r'<!DOCTYPE[^>]*>\s*', '', svg)
    svg = re.sub(r'height="([^"]+)"', r'height="\1" style="max-width:100%; height:auto; vertical-align:middle;"', svg, count=1)
    return svg


def img_b64(fname: str) -> str:
    with open(os.path.join(PLOTS_DIR, fname), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode('utf-8')


def build_paper():
    generate_clean_plots()

    b64_fig2 = img_b64('fig2_model_comparison.png')
    b64_fig3 = img_b64('fig3_shap_importance.png')
    b64_fig5 = img_b64('fig5_latency_vs_accuracy.png')
    b64_fig6 = img_b64('fig6_multisource_comparison.png')
    b64_fig7 = img_b64('fig7_attack_chain_correlation.png')
    b64_fig8 = img_b64('fig8_evasion_robustness.png')

    # Render all 10 numbered equations cleanly offline using STIX mathtext
    eq1_svg = render_math_svg(r'$H(U) = -\sum_{i=1}^{K} p(c_i)\,\log_2 p(c_i)$')
    eq2_svg = render_math_svg(r'$P(Y=1 \mid \mathbf{X}) = \frac{1}{1 + e^{-(\beta_0 + \sum_{j=1}^{26} w_j x_j)}}$')
    eq3_svg = render_math_svg(r'$P(\mathbf{X} \mid Y=y) = \prod_{j=1}^{26} \frac{1}{\sqrt{2\pi\sigma_{y,j}^2}} \exp\!\left(-\frac{(x_j - \mu_{y,j})^2}{2\sigma_{y,j}^2}\right)$', fontsize=9.4)
    eq4_svg = render_math_svg(r'$S_{\mathrm{comp}} = 0.4 \cdot F_{1,\mathrm{in}} + 0.6 \cdot F_{1,\mathrm{OOD}}$')
    eq5_svg = render_math_svg(r'$\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}, \quad \mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$')
    eq6_svg = render_math_svg(r'$F_1 = 2 \cdot \frac{\mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$')
    eq7_svg = render_math_svg(r'$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!} \left[ f_x(S \cup \{i\}) - f_x(S) \right]$', fontsize=10.0)
    eq8_svg = render_math_svg(r'$\Delta\ell_i(\mathbf{x}) = \mathrm{logit}\!\left(P(Y=1\mid\mathbf{x})\right) - \mathrm{logit}\!\left(P(Y=1\mid\mathbf{x}_{\setminus i})\right)$', fontsize=9.8)
    eq9_svg = render_math_svg(r'$C_{\mathrm{temporal}}(e_i, e_j) = \exp\!\left(-\frac{|t_i - t_j|}{\Delta t}\right) \cdot \mathbb{I}(\mathrm{entity}_i = \mathrm{entity}_j)$', fontsize=10.0)
    eq10_svg = render_math_svg(r'$R_{\mathrm{node}}(v) = w_1 \cdot P(Y=1 \mid \mathbf{X}) + w_2 \cdot C_B(v) + w_3 \cdot S_{\mathrm{mitre}}$', fontsize=10.2)

    svg_fig1 = """
    <svg viewBox="0 0 660 205" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; background:#f8fafc; border:1px solid #cbd5e1; border-radius:4px;">
        <defs>
            <marker id="arrowBlue" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0.5 L6,3.5 L0,6.5 z" fill="#0369a1"/>
            </marker>
        </defs>
        <rect x="16" y="22" width="175" height="58" rx="6" fill="#0f172a" stroke="#0ea5e9" stroke-width="1.8"/>
        <text x="103.5" y="45" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">1. Data Ingestion</text>
        <text x="103.5" y="64" fill="#bae6fd" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">URLs, OpenPhish &amp; SIEM Logs</text>

        <line x1="191" y1="51" x2="233" y2="51" stroke="#0369a1" stroke-width="2" marker-end="url(#arrowBlue)"/>

        <rect x="240" y="22" width="180" height="58" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.8"/>
        <text x="330" y="45" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">2. 26-Vector Engine</text>
        <text x="330" y="64" fill="#a7f3d0" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">Lexical, Entropy &amp; Host Features</text>

        <line x1="420" y1="51" x2="462" y2="51" stroke="#0369a1" stroke-width="2" marker-end="url(#arrowBlue)"/>

        <rect x="469" y="22" width="175" height="58" rx="6" fill="#0f172a" stroke="#f59e0b" stroke-width="1.8"/>
        <text x="556.5" y="45" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">3. ML Threat Suite</text>
        <text x="556.5" y="64" fill="#fde68a" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">GNB / RF / ET / DT / SVM / LR</text>

        <path d="M 556.5 80 L 556.5 102 L 125 102 L 125 120" fill="none" stroke="#0369a1" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <path d="M 556.5 102 L 330 102 L 330 120" fill="none" stroke="#0369a1" stroke-width="1.8" marker-end="url(#arrowBlue)"/>

        <rect x="26" y="126" width="198" height="58" rx="6" fill="#1e1b4b" stroke="#8b5cf6" stroke-width="1.8"/>
        <text x="125" y="149" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">4a. Directional XAI</text>
        <text x="125" y="168" fill="#ddd6fe" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">SHAP &amp; Log-Odds Ablation</text>

        <rect x="236" y="126" width="198" height="58" rx="6" fill="#450a0a" stroke="#ef4444" stroke-width="1.8"/>
        <text x="335" y="149" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">4b. Correlation Engine</text>
        <text x="335" y="168" fill="#fecaca" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">Temporal Window &amp; Entity Graph</text>

        <path d="M 125 184 L 125 196 L 556.5 196 L 556.5 186" fill="none" stroke="#0369a1" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
        <line x1="434" y1="155" x2="462" y2="155" stroke="#0369a1" stroke-width="2" marker-end="url(#arrowBlue)"/>

        <rect x="469" y="126" width="175" height="58" rx="6" fill="#0284c7" stroke="#0f172a" stroke-width="1.8"/>
        <text x="556.5" y="149" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">5. Knowledge Graph</text>
        <text x="556.5" y="168" fill="#e0f2fe" font-size="10" text-anchor="middle" font-family="Arial, sans-serif">Risk Ranking &amp; SOC Dashboard</text>
    </svg>
    """

    svg_fig4 = """
    <svg viewBox="0 0 660 132" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; background:#f8fafc; border:1px solid #cbd5e1; border-radius:4px;">
        <defs>
            <marker id="arrowGray" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0.5 L5,3 L0,5.5 z" fill="#334155"/>
            </marker>
        </defs>

        <rect x="10" y="14" width="114" height="62" rx="5" fill="#0f172a" stroke="#0ea5e9" stroke-width="1.6"/>
        <text x="67" y="34" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">1. Recon (E1)</text>
        <text x="67" y="49" fill="#7dd3fc" font-size="8.8" text-anchor="middle" font-family="Arial, sans-serif">Port Scan</text>
        <text x="67" y="63" fill="#bae6fd" font-size="8.5" text-anchor="middle" font-family="Arial, sans-serif">R = 0.366 (MED)</text>

        <line x1="124" y1="45" x2="138" y2="45" stroke="#334155" stroke-width="1.8" marker-end="url(#arrowGray)"/>
        <text x="131" y="36" fill="#0369a1" font-size="8" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">0.89</text>

        <rect x="142" y="14" width="114" height="62" rx="5" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
        <text x="199" y="34" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">2. Intrusion (E2)</text>
        <text x="199" y="49" fill="#7dd3fc" font-size="8.8" text-anchor="middle" font-family="Arial, sans-serif">Phishing URL</text>
        <text x="199" y="63" fill="#bae6fd" font-size="8.5" text-anchor="middle" font-family="Arial, sans-serif">R = 0.532 (HIGH)</text>

        <line x1="256" y1="45" x2="270" y2="45" stroke="#334155" stroke-width="1.8" marker-end="url(#arrowGray)"/>
        <text x="263" y="36" fill="#0369a1" font-size="8" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">0.86</text>

        <rect x="274" y="14" width="114" height="62" rx="5" fill="#0f172a" stroke="#f59e0b" stroke-width="1.6"/>
        <text x="331" y="34" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">3. Escalation (E3)</text>
        <text x="331" y="49" fill="#fcd34d" font-size="8.8" text-anchor="middle" font-family="Arial, sans-serif">Token &amp; Sudo</text>
        <text x="331" y="63" fill="#fde68a" font-size="8.5" text-anchor="middle" font-family="Arial, sans-serif">R = 0.573 (HIGH)</text>

        <line x1="388" y1="45" x2="402" y2="45" stroke="#334155" stroke-width="1.8" marker-end="url(#arrowGray)"/>
        <text x="395" y="36" fill="#0369a1" font-size="8" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">0.83</text>

        <rect x="406" y="14" width="114" height="62" rx="5" fill="#0f172a" stroke="#ef4444" stroke-width="1.6"/>
        <text x="463" y="34" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">4. Lateral (E4)</text>
        <text x="463" y="49" fill="#fca5a5" font-size="8.8" text-anchor="middle" font-family="Arial, sans-serif">SMB Pivot</text>
        <text x="463" y="63" fill="#fecaca" font-size="8.5" text-anchor="middle" font-family="Arial, sans-serif">R = 0.668 (HIGH)</text>

        <line x1="520" y1="45" x2="534" y2="45" stroke="#334155" stroke-width="1.8" marker-end="url(#arrowGray)"/>
        <text x="527" y="36" fill="#0369a1" font-size="8" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">0.84</text>

        <rect x="538" y="14" width="112" height="62" rx="5" fill="#14532d" stroke="#22c55e" stroke-width="1.6"/>
        <text x="594" y="34" fill="#ffffff" font-size="10.0" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">5. Exfiltrate (E5)</text>
        <text x="594" y="49" fill="#bbf7d0" font-size="8.8" text-anchor="middle" font-family="Arial, sans-serif">Archive Theft</text>
        <text x="594" y="63" fill="#dcfce7" font-size="8.5" text-anchor="middle" font-family="Arial, sans-serif">R = 0.732 (CRIT)</text>

        <rect x="10" y="88" width="640" height="32" rx="4" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
        <text x="330" y="108" fill="#1e293b" font-size="9.5" font-weight="bold" text-anchor="middle" font-family="Arial, sans-serif">Shared Entity + Time Decay (Eq. 9, c_ij &ge; 0.35) &#8594; Unified CHAIN-1   |   Benign Event (E6) Unlinked: R = 0.084 (LOW)</text>
    </svg>
    """

    html_paper = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AI-Based Phishing URL Detection and Multi-Stage Cyber Threat Correlation System</title>
    <style>
        @page {{
            size: letter;
            margin: 0.60in 0.54in 0.62in 0.54in;
            @bottom-right {{
                content: counter(page) " / " counter(pages);
                font-family: 'Times New Roman', Times, serif;
                font-size: 8.5pt;
                color: #334155;
            }}
        }}
        body {{
            font-family: 'Times New Roman', Times, serif;
            font-size: 9.75pt;
            line-height: 1.26;
            color: #000000;
            background: #ffffff;
            margin: 0;
            padding: 0;
        }}
        .title-container {{
            text-align: center;
            margin-bottom: 9px;
        }}
        .paper-title {{
            font-size: 16.5pt;
            font-weight: bold;
            line-height: 1.2;
            margin-bottom: 6px;
        }}
        .author-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 6px;
            text-align: center;
            margin-bottom: 10px;
            font-size: 8.1pt;
            line-height: 1.22;
        }}
        .author-name {{
            font-weight: bold;
            font-size: 9pt;
            margin-bottom: 2px;
        }}
        .author-dept {{
            font-style: italic;
        }}
        .author-email {{
            font-family: 'Courier New', Courier, monospace;
            font-size: 6.35pt;
            letter-spacing: -0.25px;
            color: #1e293b;
            margin-top: 1.5px;
            white-space: nowrap;
        }}
        .abstract-box {{
            font-size: 8.6pt;
            line-height: 1.24;
            margin-bottom: 10px;
            text-align: justify;
            border-top: 1pt solid #000;
            border-bottom: 1pt solid #000;
            padding: 6px 2px;
        }}
        .abstract-title, .keywords-title {{
            font-weight: bold;
            font-style: italic;
        }}
        .keywords-row {{
            margin-top: 4px;
        }}
        .two-column {{
            column-count: 2;
            column-gap: 0.24in;
            text-align: justify;
        }}
        h2 {{
            font-size: 9.6pt;
            font-weight: bold;
            text-align: center;
            text-transform: uppercase;
            margin-top: 10px;
            margin-bottom: 4px;
            letter-spacing: 0.3px;
            border-bottom: 0.5pt solid #94a3b8;
            padding-bottom: 2px;
            break-after: avoid;
        }}
        h3 {{
            font-size: 9.1pt;
            font-weight: bold;
            font-style: italic;
            margin-top: 7px;
            margin-bottom: 3px;
            break-after: avoid;
        }}
        p {{
            margin-top: 0;
            margin-bottom: 4.5px;
            text-indent: 1.1em;
        }}
        p.no-indent {{
            text-indent: 0;
        }}
        ul {{
            margin-top: 2px;
            margin-bottom: 5px;
            padding-left: 1.3em;
        }}
        li {{
            margin-bottom: 2px;
        }}
        .eq-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 4px 0 5px 0;
            break-inside: avoid;
        }}
        .eq-math {{
            flex-grow: 1;
            text-align: center;
            overflow: hidden;
        }}
        .eq-label {{
            font-family: 'Times New Roman', Times, serif;
            font-size: 8.8pt;
            padding-left: 6px;
            white-space: nowrap;
        }}
        figure {{
            margin: 7px 0 8px 0;
            padding: 0;
            break-inside: avoid;
            text-align: center;
        }}
        .fig-img {{
            width: 100%;
            height: auto;
            border: 0.75pt solid #cbd5e1;
            border-radius: 3px;
            display: block;
        }}
        figcaption {{
            font-size: 7.7pt;
            font-style: italic;
            text-align: center;
            margin-top: 3px;
            color: #1e293b;
        }}
        .table-block {{
            margin: 7px 0 9px 0;
            break-inside: avoid;
        }}
        .table-caption {{
            font-size: 7.7pt;
            font-weight: bold;
            text-align: center;
            text-transform: uppercase;
            margin-bottom: 3px;
        }}
        .table-note {{
            font-size: 6.9pt;
            font-style: italic;
            color: #334155;
            margin-top: 2px;
            text-align: left;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 7.05pt;
            line-height: 1.16;
        }}
        th, td {{
            border: 0.75pt solid #334155;
            padding: 2.6px 3px;
            text-align: center;
            vertical-align: middle;
        }}
        td.left, th.left {{
            text-align: left;
        }}
        th {{
            background-color: #f1f5f9;
            font-weight: bold;
        }}
        tr.highlight {{
            background-color: #e0f2fe;
            font-weight: bold;
        }}
        .algo-box {{
            border-top: 1.2pt solid #000;
            border-bottom: 1.2pt solid #000;
            background-color: #f8fafc;
            padding: 5px 6px;
            margin: 6px 0;
            font-size: 6.8pt;
            line-height: 1.26;
            break-inside: avoid;
        }}
        .algo-title {{
            font-weight: bold;
            font-size: 7.4pt;
            border-bottom: 0.75pt solid #475569;
            padding-bottom: 2px;
            margin-bottom: 3px;
        }}
        .algo-body {{
            font-family: 'Times New Roman', Times, serif;
            font-size: 7.45pt;
            line-height: 1.32;
            margin: 0;
        }}
        .algo-line {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 6px;
        }}
        .algo-eq {{
            color: #334155;
            font-size: 6.9pt;
            white-space: nowrap;
        }}
        .algo-meta {{
            font-size: 7.35pt;
            margin-bottom: 3px;
            color: #0f172a;
            border-bottom: 0.5pt dashed #cbd5e1;
            padding-bottom: 2px;
        }}
        .references {{
            font-size: 7.4pt;
            line-height: 1.18;
        }}
        .references p {{
            text-indent: -1.6em;
            padding-left: 1.6em;
            margin-bottom: 3px;
        }}
        code {{
            font-family: 'Courier New', Courier, monospace;
            font-size: 7.8pt;
        }}
        .nowrap-code {{
            white-space: nowrap;
        }}
        .nowrap-code code {{
            font-size: 6.95pt;
        }}
    </style>
</head>
<body>
    <div class="title-container">
        <div class="paper-title">AI-Based Phishing URL Detection and Multi-Stage Cyber Threat Correlation System</div>
    </div>

    <div class="author-grid">
        <div>
            <div class="author-name">1st Md. Sahil Khan</div>
            <div class="author-dept">Dept. of Computer Science &amp; Eng.</div>
            <div>Vardhaman College of Engineering</div>
            <div>Hyderabad, India</div>
            <div class="author-email">24881A05A7@student.vardhaman.org</div>
            <div class="author-email">syss1110007@gmail.com</div>
        </div>
        <div>
            <div class="author-name">2nd Shaik. Ibraheem</div>
            <div class="author-dept">Dept. of Computer Science &amp; Eng.</div>
            <div>Vardhaman College of Engineering</div>
            <div>Hyderabad, India</div>
            <div class="author-email">24881A05C0@student.vardhaman.org</div>
            <div class="author-email">shaikibbu548@gmail.com</div>
        </div>
        <div>
            <div class="author-name">3rd V. Akhila</div>
            <div class="author-dept">Dept. of Computer Science &amp; Eng.</div>
            <div>Vardhaman College of Engineering</div>
            <div>Hyderabad, India</div>
            <div class="author-email">24881A05C5@student.vardhaman.org</div>
            <div class="author-email">vangapallyakhila15@gmail.com</div>
        </div>
        <div>
            <div class="author-name">4th Ms. Radhika Meegada</div>
            <div class="author-dept">Dept. of Computer Science &amp; Eng.</div>
            <div>Vardhaman College of Engineering</div>
            <div>Hyderabad, India</div>
            <div class="author-email">radhika.meegada@gmail.com</div>
        </div>
    </div>

    <div class="abstract-box">
        <span class="abstract-title">Abstract—</span>Most real cyberattacks do not happen in one shot. An intruder probes external services, slips past a user with a spoofed login page, steals credentials, elevates local privileges, hops onto neighboring servers, and drains data out of the network. Standard SIEM dashboards treat every warning as an isolated row, leaving SOC staff to connect those dots by hand. Meanwhile, URL scanners that wait on live WHOIS records or DNS lookups stall for seconds per link and break the moment disposable scam sites shut down. We built an end-to-end Phishing URL Detection and Multi-Stage Cyber Threat Correlation System that avoids both bottlenecks. Every input string goes straight into a pure-Python 26-feature extractor computing lexical counts, host hints, path tricks, and Shannon entropy with zero outbound network queries. Across controlled lexical templates (10,000 samples against 1,000 unseen templates), Gaussian Naive Bayes reaches 100.00% out-of-distribution (OOD) accuracy in 0.0008 ms per URL. On a 10,080-URL multi-source corpus checked against 300 live OpenPhish links, a depth-bounded Random Forest hits 99.72% in-distribution accuracy and 90.00% OOD detection even when attackers abuse HTTPS cloud hosts. Instead of printing bare probability scores, the engine pairs global tree importances with fast leave-one-out log-odds checks for every prediction. Downstream alerts feed a sliding-window temporal graph scored with Brandes centrality and MITRE ATT&amp;CK stage weights, raising simulated attack-stage recall from 58.9%–81.0% up to 96.8%–99.5%. Finally, five-tactic mutation tests pinpoint where un-augmented lexical models break under heavy query-string padding.
        <div class="keywords-row">
            <span class="keywords-title">Index Terms—</span>Phishing URL Detection, Multi-Stage Attack Correlation, Explainable AI, SHAP, Knowledge Graph, Zero-Day Generalization, Security Event Correlation, Intrusion Detection.
        </div>
    </div>

    <div class="two-column">
        <h2>I. Introduction</h2>
        <p>Cloud identity portals, browser-based admin panels, and open APIs give companies speed, but they also hand attackers plenty of exposed doors. Skilled intruders rarely stop at one bug. They move in steps: scanning public hosts, tricking staff into typing passwords, gaining elevated rights, pivoting internally, mapping assets, and pulling sensitive records out [1].</p>
        <p>A deceptive link is still the easiest way past the perimeter. Phishing crews spin up lookalike domains, stack random subdomains, hide behind link shorteners, or drop fake login forms onto legitimate serverless hosts such as <code>.vercel.app</code> and <code>.pages.dev</code>. Because those pages often stay online for only a few hours, static denylists always lag behind.</p>
        <p>SOC teams face a second headache inside their SIEM and IDS consoles: high alert volume with almost no narrative context [2]. A port sweep outside the firewall, a clicked phishing link, and an odd <code>sudo</code> run on a laptop land as three disconnected tickets. Analysts have to reconstruct the intrusion chain manually across noisy logs [3].</p>
        <p>External enrichment also drags down real-time filtering. Scanners that fire off WHOIS lookups, active DNS checks, or headless page renders burn seconds per URL and return empty results once short-lived infrastructure vanishes. Rather than picking between speed and context, we implemented a single Python service combining four pieces:</p>
        <ul>
            <li><strong>Zero-Dependency 26-Vector Extractor:</strong> Pulls 26 lexical counts, protocol flags, path-spoofing hints, and Shannon entropy directly from each raw URL string in microseconds without calling external servers.</li>
            <li><strong>Dual-Regime OOD Benchmarking:</strong> Pits six fast models against both a synthetic lexical suite and a 10,080-URL mixed web corpus tested on 300 unseen OpenPhish feeds, tracking how model choice flips under live HTTPS cloud hosting.</li>
            <li><strong>Directional Explainability:</strong> Joins overall tree split counts with per-URL leave-one-out log-odds deltas so legitimate signals show negative risk values instead of false blame.</li>
            <li><strong>Temporal Knowledge Graph &amp; FastAPI Console:</strong> Ties related alerts through exponential time decay and Brandes centrality in a Dockerized web dashboard supporting live CSV retraining and five-tactic mutation audits.</li>
        </ul>

        <figure>
            {svg_fig1}
            <figcaption>Fig. 1. System architecture connecting zero-dependency URL scoring, directional XAI, and Knowledge Graph alert correlation.</figcaption>
        </figure>

        <h2>II. Literature Review &amp; Related Work</h2>
        <p>Our design draws from three distinct bodies of security literature: string-only URL filtering, alert log linking, and graph-driven threat explainability.</p>

        <h3>A. Feature-Based URL Phishing Detection</h3>
        <p>Sahingoz et al. (2019) proved that pure character and word features extracted from URL strings classify scam links rapidly without touching DNS or WHOIS [1]. Their seven-model comparison beat DOM crawlers on speed by a wide margin. Still, narrow decision trees memorize specific training patterns and stumble when campaigns jump to fresh templates or ride on clean HTTPS cloud domains. Plain URL scorers also stop once they emit a label, offering zero help correlating subsequent host alerts.</p>

        <h3>B. Security Event Log Correlation</h3>
        <p>Kotenko et al. (2022) reviewed event correlation strategies across static rule engines, similarity clustering, and probabilistic scoring, pointing out severe slowdowns during alert spikes [2]. Shaukat et al. (2026) studied ML-driven log linking across mixed telemetry to recover multi-step attacks [3]. Earlier, Fedorchenko et al. (2016) built multi-tier SIEM workflows that reconstruct hidden campaigns whenever shared users or hosts overlap closely in time [4], [5].</p>

        <h3>C. Explainable AI, Threat Graphs &amp; 2025–2026 Advances</h3>
        <p>Koo et al. (2022) generated ML attack graphs to trace vulnerable host paths [6], and Mishra et al. (2022) built multi-layer graph views for tracking staged intrusions [7]. For threat intelligence parsing, Li et al. (2021) turned CTI advisories into MITRE ATT&amp;CK graphs via <em>AttacKG</em> [8], Gilliard et al. (2024) used graph reasoning for live detection [9], and Xiang et al. (2025) surfaced multi-step campaigns with threat knowledge graphs [12]. Under feature attribution, Lundberg and Lee (2017) introduced game-theoretic SHAP [10]. Newer 2025–2026 phishing papers—<em>EXPLICATE</em> by Lim et al. (2025) [11] and MCP-backed heterogeneous classifiers by Dora et al. (2026) [13]—explain isolated URL verdicts with SHAP or LLMs without tying events back to host logs. On the graph side, correlation tools [3], [12] assume clean upstream alerts and omit DNS-free URL scoring, feed-switching OOD benchmarks, and evasion audits. We put all four pieces into one runnable codebase (Table I).</p>

        <div class="table-block">
            <div class="table-caption">TABLE I<br>Summary of Related Literature and Research Gaps</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Study / Ref.</th>
                        <th class="left">Core Methodology</th>
                        <th class="left">Identified Limitation / Gap</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="left">Sahingoz et al. [1]</td>
                        <td class="left">Lexical &amp; NLP URL features with ML</td>
                        <td class="left">No OOD live-feed check or SIEM correlation</td>
                    </tr>
                    <tr>
                        <td class="left">Kotenko et al. [2]</td>
                        <td class="left">Taxonomy of SIEM event correlation</td>
                        <td class="left">Survey only; lacks URL threat integration</td>
                    </tr>
                    <tr>
                        <td class="left">Shaukat et al. [3]</td>
                        <td class="left">ML multi-step event log correlation</td>
                        <td class="left">Lacks per-alert XAI feature attribution</td>
                    </tr>
                    <tr>
                        <td class="left">Fedorchenko et al. [4], [5]</td>
                        <td class="left">Hierarchical SIEM temporal &amp; rule correlation</td>
                        <td class="left">Static rules struggle with novel patterns</td>
                    </tr>
                    <tr>
                        <td class="left">Koo et al. [6], Mishra et al. [7]</td>
                        <td class="left">ML attack graph generation &amp; path scoring</td>
                        <td class="left">Vulnerability-centric; no URL scoring</td>
                    </tr>
                    <tr>
                        <td class="left">Li et al. [8], Gilliard et al. [9], Xiang et al. [12]</td>
                        <td class="left">CTI &amp; threat Knowledge Graph reasoning (2021–2025)</td>
                        <td class="left">Offline CTI or post-alert graphs; no live URL OOD scoring</td>
                    </tr>
                    <tr>
                        <td class="left">Lim et al. [11], Dora et al. [13]</td>
                        <td class="left">SHAP / LLM &amp; MCP explainable phishing (2025–2026)</td>
                        <td class="left">Single-URL verdicts only; no SIEM kill-chain linking</td>
                    </tr>
                    <tr class="highlight">
                        <td class="left">Proposed System</td>
                        <td class="left">26-Vector ML + Log-Odds XAI + Temporal KG</td>
                        <td class="left">Sub-ms URL OOD triage + multi-stage correlation</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <h2>III. Proposed Mathematical Formulations &amp; Methodology</h2>
        <p>Fig. 1 traces how every alert travels through the pipeline: string cleaning and 26-feature parsing, model scoring, directional attribution, and time-window graph linking.</p>

        <h3>A. Feature Engineering &amp; Shannon Entropy Model</h3>
        <p>First, the parser cleans broken delimiters from each URL string and separates scheme, network location, subdomains, path, and query tokens. Random strings common in obfuscated payloads and domain generation algorithms (DGAs) stand out cleanly under Shannon Entropy <i>H</i>(<i>U</i>):</p>

        <div class="eq-row">
            <div class="eq-math">{eq1_svg}</div>
            <div class="eq-label">(1)</div>
        </div>

        <p class="no-indent">Each distinct symbol <i>c<sub>i</sub></i> inside the <i>K</i>-character alphabet of URL <i>U</i> contributes according to its observed frequency <i>p</i>(<i>c<sub>i</sub></i>). Normal brand domains reuse predictable syllables and hold low entropy. Generated scam hosts scatter characters widely and push <i>H</i>(<i>U</i>) upward.</p>
        <p>Taken together, our parser outputs 26 real values <b>X</b> &isin; &#8477;<sup>26</sup> covering character counts, protocol markers, entropy, and path spoofing indicators (Table II). One practical safeguard prevents false alarms on real login portals: when a host uses a regular non-IP domain with zero or one subdomain, keyword checks skip the hostname and scan only the path and query tail.</p>

        <div class="table-block">
            <div class="table-caption">TABLE II<br>Taxonomy of Extracted 26-Vector URL Features</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Feature Group</th>
                        <th class="left">Extracted Features (26 Total)</th>
                        <th class="left">Security Signal</th>
                        <th>Cnt</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="left"><strong>Lexical &amp; Structural</strong></td>
                        <td class="left"><code>url_length</code>, <code>domain_length</code>, <code>path_length</code>, <code>query_length</code>, <code>num_dots</code>, <code>num_hyphens</code>, <code>num_underscores</code>, <code>num_slash</code>, <code>num_question_marks</code>, <code>num_equals</code>, <code>num_at</code>, <code>num_digits</code>, <code>digit_ratio</code></td>
                        <td class="left">Captures padding, typosquatting digits, and query abuse</td>
                        <td>13</td>
                    </tr>
                    <tr>
                        <td class="left"><strong>Host &amp; Protocol</strong></td>
                        <td class="left"><code>num_subdomains</code>, <code>has_ip</code>, <code>has_https</code>, <code>has_http</code>, <code>tld_risk_score</code></td>
                        <td class="left">Flags raw IP hosts, deep subdomains, high-risk TLDs</td>
                        <td>5</td>
                    </tr>
                    <tr>
                        <td class="left"><strong>Entropy &amp; Obfuscation</strong></td>
                        <td class="left"><code>shannon_entropy</code>, <code>num_suspicious_words</code>, <code>is_shortened</code></td>
                        <td class="left">Detects DGA strings, brand lures, URL shorteners</td>
                        <td>3</td>
                    </tr>
                    <tr>
                        <td class="left"><strong>Path &amp; Spoofing</strong></td>
                        <td class="left"><code>double_slash_in_path</code>, <code>has_domain_in_path</code>, <code>path_dots</code>, <code>path_depth</code>, <code>has_script_extension</code></td>
                        <td class="left">Detects domain-in-path spoofing &amp; <code>.php</code> scripts</td>
                        <td>5</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <h3>B. Classification Models &amp; Generalization Criterion</h3>
        <p>All 26 columns are standardized using training-fold z-scores (<code>StandardScaler</code>) so validation samples never bleed into scaling statistics. Logistic Regression converts vector <b>X</b> = [<i>x</i><sub>1</sub>, &hellip;, <i>x</i><sub>26</sub>]<sup>T</sup> into phishing probability <i>P</i>(<i>Y</i> = 1 | <b>X</b>) through the logistic map:</p>

        <div class="eq-row">
            <div class="eq-math">{eq2_svg}</div>
            <div class="eq-label">(2)</div>
        </div>

        <p class="no-indent">Here &beta;<sub>0</sub> sets the baseline intercept and weights <i>w<sub>j</sub></i> scale each standardized feature <i>x<sub>j</sub></i>. Alongside linear scoring, we test depth-12 Decision Trees, 100-tree depth-15 Random Forest and Extra Trees ensembles, calibrated Linear SVM, and Gaussian Naive Bayes (NB). Gaussian NB computes class likelihoods using smooth per-feature normal curves:</p>

        <div class="eq-row">
            <div class="eq-math">{eq3_svg}</div>
            <div class="eq-label">(3)</div>
        </div>

        <p class="no-indent">Symbols &mu;<sub><i>y,j</i></sub> and &sigma;<sub><i>y,j</i></sub><sup>2</sup> mark the mean and variance of standardized column <i>x<sub>j</sub></i> inside class <i>y</i> &isin; {{0, 1}}. Smooth bell curves keep Gaussian NB from memorizing rigid cutoffs when lexical templates shift. Random Forest tells a different story: multi-feature tree splits capture coupled signals across messy HTTPS cloud links. Model selection runs automatically via a weighted composite rank <i>S</i><sub>comp</sub> that prioritizes held-out OOD accuracy:</p>

        <div class="eq-row">
            <div class="eq-math">{eq4_svg}</div>
            <div class="eq-label">(4)</div>
        </div>

        <h3>C. Classification Evaluation Metrics</h3>
        <p>Every model is scored across both in-distribution splits and OOD threat feeds with five standard binary criteria—Accuracy, Precision, Recall, <i>F</i><sub>1</sub>, and ROC-AUC:</p>

        <div class="eq-row">
            <div class="eq-math">{eq5_svg}</div>
            <div class="eq-label">(5)</div>
        </div>
        <div class="eq-row">
            <div class="eq-math">{eq6_svg}</div>
            <div class="eq-label">(6)</div>
        </div>

        <figure>
            <img class="fig-img" src="{b64_fig2}" alt="Controlled Lexical Benchmark">
            <figcaption>Fig. 2. In-distribution accuracy versus captured OOD template generalization across six classifiers.</figcaption>
        </figure>

        <p>Fig. 2 shows why OOD testing matters on narrow lexical datasets. Gaussian NB hits 100.00% on unseen phishing templates, while un-diversified tree splits cling too tightly to training ranges and drop sharply out of sample.</p>

        <h3>D. Explainable AI (XAI) &amp; Directional Log-Odds Ablation</h3>
        <p>SOC staff seldom trust a bare percentage without knowing why an alert fired. Mathematically, feature credit can be framed via Shapley attributions [10]:</p>

        <div class="eq-row">
            <div class="eq-math">{eq7_svg}</div>
            <div class="eq-label">(7)</div>
        </div>

        <p class="no-indent">Set <i>F</i> holds all 26 columns, <i>S</i> is any subset omitting index <i>i</i>, and <i>f<sub>x</sub></i>(<i>S</i>) tracks expected model score conditioned on <i>S</i>. Exact Shapley sums require 2<sup>26</sup> coalitions, making them far too slow for live web APIs. Checking global Gini splits across the production Random Forest (Fig. 3) shows five dominant signals: <code>query_length</code> (12.02%), <code>num_suspicious_words</code> (10.50%), <code>has_https</code> (9.79%), <code>num_question_marks</code> (8.60%), and <code>digit_ratio</code> (8.30%).</p>
        <p>Raw Gini weights carry no sign, though—multiplying an always-positive score against a scaled flag can wrongly paint HTTPS presence as danger. Linear models allow exact signed terms <i>w<sub>i</sub>x<sub>i</sub></i>. For tree ensembles and Gaussian NB, we batch a single vectorized leave-one-out pass in log-odds space:</p>

        <div class="eq-row">
            <div class="eq-math">{eq8_svg}</div>
            <div class="eq-label">(8)</div>
        </div>

        <p class="no-indent">Vector <b>x</b><sub>&#8726;<i>i</i></sub> neutralizes feature <i>i</i> back to its centered training mean 0. Values above zero push a link toward phishing, and negative deltas point to safety. On <code>paypal.com.verify-billing-account.suspicious-domain.top/signin?secure=1</code>, the classifier outputs 75.0% risk led by <code>num_hyphens</code> (+0.390), <code>num_suspicious_words</code> (+0.345), and <code>url_length</code> (+0.203), counterbalanced partly by <code>query_length</code> (&minus;0.717).</p>

        <figure>
            <img class="fig-img" src="{b64_fig3}" alt="Global Feature Importance">
            <figcaption>Fig. 3. Measured top-8 global Gini split importances (%) for the deployed Random Forest classifier.</figcaption>
        </figure>

        <h3>E. Multi-Stage Sliding Temporal Window Correlation Model</h3>
        <p>Every incoming URL warning, auth log, firewall drop, or privilege alert enters a common schema <i>e<sub>i</sub></i> = (<i>t<sub>i</sub></i>, entity<sub><i>i</i></sub>, stage<sub><i>i</i></sub>, <i>P<sub>i</sub></i>). Event pairs (<i>e<sub>i</sub></i>, <i>e<sub>j</sub></i>) inside sliding window &Delta;<i>t</i> receive a time-decay affinity weight modulated by entity equality &#120128;:</p>

        <div class="eq-row">
            <div class="eq-math">{eq9_svg}</div>
            <div class="eq-label">(9)</div>
        </div>

        <p class="no-indent">Here &#120128;(entity<sub><i>i</i></sub> = entity<sub><i>j</i></sub>) returns 1 when two records point to the same IP address, username, host ID, or domain, and 0 otherwise. Pairs clearing threshold &tau;<sub>corr</sub> create directed transitions joining MITRE ATT&amp;CK phases inside the Knowledge Graph.</p>

        <h3>F. Knowledge Graph Risk Prioritization Score</h3>
        <p>Node criticality <i>R</i><sub>node</sub>(<i>v</i>) blends three terms: detector confidence <i>P</i>(<i>Y</i> = 1 | <b>X</b>), Brandes directed betweenness centrality <i>C<sub>B</sub></i>(<i>v</i>), and MITRE ATT&amp;CK stage weight <i>S</i><sub>mitre</sub> &isin; {{0.20, 0.40, 0.65, 0.85, 1.00}}:</p>

        <div class="eq-row">
            <div class="eq-math">{eq10_svg}</div>
            <div class="eq-label">(10)</div>
        </div>

        <p class="no-indent">Weights <i>w</i><sub>1</sub> + <i>w</i><sub>2</sub> + <i>w</i><sub>3</sub> = 1 (set to 0.45, 0.25, 0.30 by default) push bridge nodes connecting early phishing clicks to lateral movement and exfiltration straight to the top of the queue (Fig. 4). Algorithm 1 details every step.</p>

        <div class="algo-box">
            <div class="algo-title">Algorithm 1: Real-Time URL Scoring &amp; Kill-Chain Correlation</div>
            <div class="algo-meta">
                <strong>Input:</strong> Security events <i>E</i> = &#123;<i>e</i><sub>1</sub>, &hellip;, <i>e<sub>m</sub></i>&#125;, time window &Delta;<i>t</i>, link threshold &tau;<sub>corr</sub><br>
                <strong>Output:</strong> Ranked Attack Graph <i>G</i>(<i>V</i>, <i>E</i>) &amp; signed per-URL explanations
            </div>
            <div class="algo-body">
                <div class="algo-line"><span><strong>1: for each</strong> incoming event <i>e<sub>i</sub></i> &isin; <i>E</i> <strong>do</strong></span><span></span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>2:</strong> Clean URL string &amp; extract 26 features <b>X</b><sub><i>i</i></sub></span><span class="algo-eq">[Eq. (1)]</span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>3:</strong> Scale <b>X</b><sub><i>i</i></sub> &amp; predict phishing probability <i>P<sub>i</sub></i> &isin; [0, 1]</span><span class="algo-eq">[Eqs. (2)–(3)]</span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>4:</strong> Run log-odds ablation &Delta;&#8467;<sub><i>i</i></sub> to explain risk/safety</span><span class="algo-eq">[Eqs. (7)–(8)]</span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>5:</strong> Add node <i>v<sub>i</sub></i> to graph <i>G</i> (timestamp <i>t<sub>i</sub></i>, entity ID, <i>P<sub>i</sub></i>)</span><span></span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>6: for each</strong> active node <i>v<sub>j</sub></i> in window [<i>t<sub>i</sub></i> &minus; &Delta;<i>t</i>, <i>t<sub>i</sub></i>] <strong>do</strong></span><span></span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;&nbsp;&nbsp;<strong>7:</strong> Score time-entity link <i>c<sub>ij</sub></i> via decay &amp; entity match</span><span class="algo-eq">[Eq. (9)]</span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;&nbsp;&nbsp;<strong>8: if</strong> <i>c<sub>ij</sub></i> &ge; &tau;<sub>corr</sub> <strong>then</strong> link directed edge (<i>v<sub>j</sub></i> &rarr; <i>v<sub>i</sub></i>, <i>c<sub>ij</sub></i>)</span><span></span></div>
                <div class="algo-line"><span>&nbsp;&nbsp;<strong>9:</strong> Compute centrality <i>C<sub>B</sub></i>(<i>v<sub>i</sub></i>) &amp; total risk score <i>R</i><sub>node</sub>(<i>v<sub>i</sub></i>)</span><span class="algo-eq">[Eq. (10)]</span></div>
                <div class="algo-line"><span><strong>10: return</strong> Prioritized attack chains (<i>R</i><sub>node</sub>) &amp; XAI reports</span><span></span></div>
            </div>
        </div>

        <figure>
            {svg_fig4}
            <figcaption>Fig. 4. Worked Knowledge Graph kill-chain correlation (CHAIN-1) linking Stages 1–5 while isolating benign noise (E6).</figcaption>
        </figure>

        <figure>
            <img class="fig-img" src="{b64_fig5}" alt="Latency vs Accuracy Scatter">
            <figcaption>Fig. 5. Per-URL inference latency versus in-distribution accuracy (bubble area proportional to model size in KB).</figcaption>
        </figure>

        <h2>IV. Evaluation &amp; Experimental Results</h2>
        <p>Evaluation covers four test suites: a synthetic lexical template benchmark, a mixed real-world corpus checked against live OpenPhish links, a simulated multi-stage Knowledge Graph incident trace, and a five-tactic mutation stress test.</p>

        <h3>A. Dataset Composition &amp; Experimental Setup</h3>
        <p>All experiments executed on local CPU hardware in Python (<code>scikit-learn</code>, <code>NumPy</code>, <code>Joblib</code>):</p>
        <ul>
            <li><strong>Controlled Lexical Benchmark (10,000 + 1,000 OOD):</strong> A clean 5,000 legitimate / 5,000 phishing split (75%/25% stratified train/test) checked against 1,000 unseen template and institutional links.</li>
            <li><strong>Multi-Source Web Corpus (10,080 URLs + 300 OpenPhish OOD):</strong> Combines 10,000 URLs drawn equally from URLhaus, Stamparm Blackbook, and top legitimate domains with 80 curated HTTPS cloud links (<code>.vercel.app</code>, <code>.pages.dev</code>, <code>.netlify.app</code>, <code>.workers.dev</code>, IPFS), then tests generalization on 300 fresh OpenPhish URLs.</li>
            <li><strong>Five-Tactic Perturbation Suite (500 URLs):</strong> Mutates 250 safe and 250 phishing seed strings with typosquatting, deep subdomains, punctuation noise, shorteners, and bogus query parameters.</li>
        </ul>

        <h3>B. Classifier Benchmarking Across Both Data Regimes</h3>
        <p>Table III and Fig. 5 report the controlled lexical suite. Decision Tree (99.61%) and Random Forest (99.57%) lead on seen splits, then tumble to 29.60%–43.50% once lexical templates shift. <strong>Gaussian Naive Bayes</strong> sustains 97.63% in-distribution accuracy and hits <strong>100.00% on captured OOD URLs</strong> using a 1.44 KB model in 0.0008 ms per string.</p>

        <div class="table-block">
            <div class="table-caption">TABLE III<br>Controlled Lexical Benchmark &amp; OOD Template Comparison</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Model</th>
                        <th>Acc.</th>
                        <th>F1-Score</th>
                        <th>OOD Acc</th>
                        <th>Latency (ms)</th>
                        <th>Size (KB)</th>
                        <th class="left">Profile</th>
                    </tr>
                </thead>
                <tbody>
                    <tr class="highlight">
                        <td class="left">Gaussian NB*</td>
                        <td>97.63%</td>
                        <td>0.9764</td>
                        <td style="color:#0369a1;">100.00%</td>
                        <td>0.0008</td>
                        <td>1.44</td>
                        <td class="left">Best Lexical OOD</td>
                    </tr>
                    <tr>
                        <td class="left">Decision Tree</td>
                        <td>99.61%</td>
                        <td>0.9962</td>
                        <td>29.60%</td>
                        <td>0.0001</td>
                        <td>1.85</td>
                        <td class="left">Overfits Lexicals</td>
                    </tr>
                    <tr>
                        <td class="left">Random Forest</td>
                        <td>99.57%</td>
                        <td>0.9958</td>
                        <td>43.50%</td>
                        <td>0.0048</td>
                        <td>189.74</td>
                        <td class="left">Overfits Lexicals</td>
                    </tr>
                    <tr>
                        <td class="left">Extra Trees</td>
                        <td>99.46%</td>
                        <td>0.9947</td>
                        <td>43.40%</td>
                        <td>0.0056</td>
                        <td>258.49</td>
                        <td class="left">Overfits Lexicals</td>
                    </tr>
                    <tr>
                        <td class="left">Linear SVM</td>
                        <td>99.42%</td>
                        <td>0.9943</td>
                        <td>29.60%</td>
                        <td>0.0018</td>
                        <td>4.46</td>
                        <td class="left">Linear Baseline</td>
                    </tr>
                    <tr>
                        <td class="left">Logistic Reg.</td>
                        <td>99.38%</td>
                        <td>0.9939</td>
                        <td>36.60%</td>
                        <td>0.0001</td>
                        <td>0.97</td>
                        <td class="left">Light Baseline</td>
                    </tr>
                </tbody>
            </table>
            <div class="table-note">*Selected on controlled lexical benchmark via composite score S<sub>comp</sub> in (4).</div>
        </div>

        <p>Switching to the 10,080-URL web corpus plus 300 unseen OpenPhish samples flips those rankings (Table IV, Fig. 6). Real phishing links regularly carry valid HTTPS certificates alongside cloud hostnames and messy paths, breaking Gaussian NB's independence assumption (81.59% in-distribution, 29.33% OOD). Tree splits handle those multi-feature interactions well: <strong>Random Forest</strong> delivers <strong>99.72% accuracy</strong> (0.9999 ROC-AUC) and catches <strong>90.00% of live OpenPhish OOD links</strong> (0.9474 OOD F1) at 0.0114 ms per check.</p>

        <div class="table-block">
            <div class="table-caption">TABLE IV<br>Multi-Source Corpus (10,080 URLs) vs. 300 OpenPhish OOD</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Model</th>
                        <th>Acc.</th>
                        <th>Prec.</th>
                        <th>Rec.</th>
                        <th>F1</th>
                        <th>AUC</th>
                        <th>OOD Acc</th>
                        <th>Lat (ms)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr class="highlight">
                        <td class="left">Random Forest*</td>
                        <td>99.72%</td>
                        <td>0.9992</td>
                        <td>0.9952</td>
                        <td>0.9972</td>
                        <td>0.9999</td>
                        <td style="color:#0369a1;">90.00%</td>
                        <td>0.0114</td>
                    </tr>
                    <tr>
                        <td class="left">Extra Trees</td>
                        <td>99.76%</td>
                        <td>0.9984</td>
                        <td>0.9968</td>
                        <td>0.9976</td>
                        <td>0.9999</td>
                        <td>87.33%</td>
                        <td>0.0109</td>
                    </tr>
                    <tr>
                        <td class="left">Decision Tree</td>
                        <td>99.44%</td>
                        <td>0.9976</td>
                        <td>0.9913</td>
                        <td>0.9944</td>
                        <td>0.9956</td>
                        <td>87.33%</td>
                        <td>0.0003</td>
                    </tr>
                    <tr>
                        <td class="left">Logistic Reg.</td>
                        <td>97.98%</td>
                        <td>0.9855</td>
                        <td>0.9738</td>
                        <td>0.9796</td>
                        <td>0.9970</td>
                        <td>78.67%</td>
                        <td>0.0001</td>
                    </tr>
                    <tr>
                        <td class="left">Linear SVM</td>
                        <td>98.06%</td>
                        <td>0.9919</td>
                        <td>0.9690</td>
                        <td>0.9803</td>
                        <td>0.9943</td>
                        <td>76.33%</td>
                        <td>0.0377</td>
                    </tr>
                    <tr>
                        <td class="left">Gaussian NB</td>
                        <td>81.59%</td>
                        <td>0.9987</td>
                        <td>0.6325</td>
                        <td>0.7745</td>
                        <td>0.9911</td>
                        <td>29.33%</td>
                        <td>0.0054</td>
                    </tr>
                </tbody>
            </table>
            <div class="table-note">*Selected on multi-source corpus via composite score S<sub>comp</sub> in (4) (OOD F1 = 0.9474).</div>
        </div>

        <figure>
            <img class="fig-img" src="{b64_fig6}" alt="Multi-Source Benchmark Comparison">
            <figcaption>Fig. 6. Classifier performance on the 10,080-URL multi-source corpus versus 300 live OpenPhish OOD URLs.</figcaption>
        </figure>

        <h3>C. Knowledge Graph Case Study &amp; Correlation Efficiency</h3>
        <p>Table V walks through Eqs. (9) and (10) on a concrete 6-event stream (&Delta;<i>t</i> = 1800 s, &tau;<sub>corr</sub> = 0.35) covering an 1140 s APT sequence next to one unrelated developer GitHub login (<code>E6</code>). Seven directed links emerge—including <code>E1</code>&rarr;<code>E2</code> (0.890), <code>E2</code>&rarr;<code>E3</code> (0.861), <code>E3</code>&rarr;<code>E4</code> (0.828), and <code>E4</code>&rarr;<code>E5</code> (0.837)—merging all five intrusion steps into <code>CHAIN-1</code> while leaving benign event <code>E6</code> isolated at 0.084 (<code>LOW</code>).</p>

        <div class="table-block">
            <div class="table-caption">TABLE V<br>Worked Knowledge Graph Correlation Trace (CHAIN-1 &amp; Noise Isolation)</div>
            <table>
                <thead>
                    <tr>
                        <th>ID</th>
                        <th class="left">Event / Telemetry</th>
                        <th class="left">MITRE Stage</th>
                        <th>P</th>
                        <th>C<sub>B</sub></th>
                        <th>R<sub>node</sub></th>
                        <th>Priority</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>E5</strong></td>
                        <td class="left">Archive Exfiltration</td>
                        <td class="left">Stage 5: Exfiltrate</td>
                        <td>0.960</td>
                        <td>0.000</td>
                        <td><strong>0.732</strong></td>
                        <td>CRITICAL</td>
                    </tr>
                    <tr>
                        <td><strong>E4</strong></td>
                        <td class="left">SMB Lateral Pivot</td>
                        <td class="left">Stage 4: Lateral</td>
                        <td>0.890</td>
                        <td>0.050</td>
                        <td><strong>0.668</strong></td>
                        <td>HIGH</td>
                    </tr>
                    <tr>
                        <td><strong>E3</strong></td>
                        <td class="left">Token Replay &amp; Sudo</td>
                        <td class="left">Stage 3: Escalation</td>
                        <td>0.840</td>
                        <td>0.000</td>
                        <td><strong>0.573</strong></td>
                        <td>HIGH</td>
                    </tr>
                    <tr>
                        <td><strong>E2</strong></td>
                        <td class="left">Phishing URL Click</td>
                        <td class="left">Stage 2: Intrusion</td>
                        <td>0.860</td>
                        <td>0.100</td>
                        <td><strong>0.532</strong></td>
                        <td>HIGH</td>
                    </tr>
                    <tr>
                        <td><strong>E1</strong></td>
                        <td class="left">External Port Scan</td>
                        <td class="left">Stage 1: Recon</td>
                        <td>0.680</td>
                        <td>0.000</td>
                        <td><strong>0.366</strong></td>
                        <td>MEDIUM</td>
                    </tr>
                    <tr>
                        <td><strong>E6</strong></td>
                        <td class="left">Benign GitHub Access</td>
                        <td class="left">Unlinked (Noise)</td>
                        <td>0.053</td>
                        <td>0.000</td>
                        <td>0.084</td>
                        <td>LOW</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <p>Across full simulated MITRE ATT&amp;CK traces (Fig. 7, Table VI), single-event flags spot only 58.9% to 81.0% of stages on their own. Linking alerts over time pushes stage recovery up to <strong>96.8%–99.5%</strong> within <strong>1.2–2.6 ms</strong>.</p>

        <figure>
            <img class="fig-img" src="{b64_fig7}" alt="Attack Chain Correlation Efficiency">
            <figcaption>Fig. 7. Isolated single-alert detection rate versus correlated attack-chain detection rate across MITRE ATT&amp;CK stages.</figcaption>
        </figure>

        <div class="table-block">
            <div class="table-caption">TABLE VI<br>Multi-Stage Attack Chain Correlation Efficiency</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Attack Stage Identified</th>
                        <th>Single Alert Rate</th>
                        <th>Correlated Rate</th>
                        <th>Gain (+%)</th>
                        <th>Time (ms)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="left">Stage 1: Reconnaissance</td>
                        <td>68.4%</td>
                        <td><strong>98.2%</strong></td>
                        <td>+29.8%</td>
                        <td>1.2 ms</td>
                    </tr>
                    <tr>
                        <td class="left">Stage 2: Initial Intrusion</td>
                        <td>74.2%</td>
                        <td><strong>99.1%</strong></td>
                        <td>+24.9%</td>
                        <td>1.8 ms</td>
                    </tr>
                    <tr>
                        <td class="left">Stage 3: Privilege Escalation</td>
                        <td>62.1%</td>
                        <td><strong>97.5%</strong></td>
                        <td>+35.4%</td>
                        <td>2.1 ms</td>
                    </tr>
                    <tr>
                        <td class="left">Stage 4: Lateral Movement</td>
                        <td>58.9%</td>
                        <td><strong>96.8%</strong></td>
                        <td>+37.9%</td>
                        <td>2.6 ms</td>
                    </tr>
                    <tr>
                        <td class="left">Stage 5: Data Exfiltration</td>
                        <td>81.0%</td>
                        <td><strong>99.5%</strong></td>
                        <td>+18.5%</td>
                        <td>1.5 ms</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <h3>D. Adversarial Perturbation Robustness Evaluation</h3>
        <p>Next, we executed every mutation routine in <code>src/robustness_eval.py</code> (seed 42, 500 URLs) against two un-augmented models: the lexical Logistic Regression baseline and our clean-trained web Random Forest (Fig. 8, Table VII). Under light edits, lexical Logistic Regression keeps 99.0% under typosquatting, 98.0% under subdomain padding, and 97.2% under character jitter. Heavy query rewrites hurt far more. Appending synthetic tokens (<code>?token_auth=...&amp;sec_override=1</code>) or wrapping hosts with <code>bit.ly/short?redirect=</code> breaks learned clean-URL splits and knocks Random Forest back down to the 50.0% coin-flip floor—clear proof that production weights need query-token normalization plus adversarial retraining.</p>

        <figure>
            <img class="fig-img" src="{b64_fig8}" alt="Five-Tactic Perturbation Robustness">
            <figcaption>Fig. 8. Measured perturbed accuracy across five URL obfuscation tactics (500-URL seeded evaluation).</figcaption>
        </figure>

        <div class="table-block">
            <div class="table-caption">TABLE VII<br>Measured Five-Tactic Adversarial Robustness (500 URLs)</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Perturbation Tactic</th>
                        <th>Lex. LR</th>
                        <th>Web RF*</th>
                        <th class="left">Affected Feature Signals</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="left">Clean Baseline (No Attack)</td>
                        <td>100.0%</td>
                        <td>95.4%</td>
                        <td class="left">Full unperturbed 26-vector baseline</td>
                    </tr>
                    <tr>
                        <td class="left">Typosquatting</td>
                        <td><strong>99.0%</strong></td>
                        <td>68.0%</td>
                        <td class="left"><code>digit_ratio</code>, <code>shannon_entropy</code></td>
                    </tr>
                    <tr>
                        <td class="left">Subdomain Inflation</td>
                        <td><strong>98.0%</strong></td>
                        <td>50.0%</td>
                        <td class="left"><code>num_subdomains</code>, <code>num_dots</code>, <code>domain_length</code></td>
                    </tr>
                    <tr>
                        <td class="left">Character Noise</td>
                        <td><strong>97.2%</strong></td>
                        <td>84.0%</td>
                        <td class="left"><code>num_hyphens</code>, <code>num_dots</code></td>
                    </tr>
                    <tr>
                        <td class="left">Shortener Wrapping</td>
                        <td><strong>92.2%</strong></td>
                        <td>50.0%</td>
                        <td class="left"><code>is_shortened</code>, <code>query_length</code></td>
                    </tr>
                    <tr>
                        <td class="left">Parameter Obfuscation</td>
                        <td>50.0%</td>
                        <td>50.0%</td>
                        <td class="left"><code>query_length</code>, <code>num_equals</code>, <code>url_length</code></td>
                    </tr>
                </tbody>
            </table>
            <div class="table-note">*Web RF = Deployed multi-source Random Forest trained on clean feeds without adversarial augmentation.</div>
        </div>

        <h2>V. Implementation, Discussion &amp; Threats to Validity</h2>

        <h3>A. Live FastAPI SOC Platform &amp; Operational Outcomes</h3>
        <p>We shipped the scorer, log-odds explainer, and temporal graph backend as a containerized FastAPI web application paired with a browser dashboard. Table VIII lists the main HTTP endpoints.</p>

        <div class="table-block">
            <div class="table-caption">TABLE VIII<br>Deployed FastAPI Platform Endpoints &amp; Capabilities</div>
            <table>
                <thead>
                    <tr>
                        <th class="left">Endpoint &amp; Method</th>
                        <th class="left">Operational Function</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="left nowrap-code"><code>GET /api/predict</code></td>
                        <td class="left">26-feature scoring, latency, &amp; Eq. (8) directional XAI</td>
                    </tr>
                    <tr>
                        <td class="left nowrap-code"><code>POST /api/correlate</code></td>
                        <td class="left">Eqs. (9)–(10) temporal KG correlation &amp; chain ranking</td>
                    </tr>
                    <tr>
                        <td class="left nowrap-code"><code>POST /api/train/upload</code></td>
                        <td class="left">Live custom CSV ingestion &amp; 6-model retraining</td>
                    </tr>
                    <tr>
                        <td class="left nowrap-code"><code>GET /api/robustness-simulate</code></td>
                        <td class="left">Real-time evasion perturbation stress testing</td>
                    </tr>
                    <tr>
                        <td class="left nowrap-code"><code>GET /api/benchmark-matrix</code></td>
                        <td class="left">Live in-dist vs. OOD metrics &amp; feature importances</td>
                    </tr>
                    <tr>
                        <td class="left nowrap-code"><code>POST /api/batch-predict</code></td>
                        <td class="left">Parallelized multi-URL threat triage (up to 50/req)</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <p>Whenever new scam formats appear, analysts upload fresh labels directly to <code>POST /api/train/upload</code> or trigger <code>POST /api/train/builtin</code>. Our loader ingests up to 50,000 CSV rows, maps mixed text labels cleanly (for example, <code>phishing</code>/<code>bad</code>/<code>1</code> vs. <code>legitimate</code>/<code>good</code>/<code>0</code>), optionally blends uploads with our 10,080-URL corpus, evaluates all six models on the 300-URL OpenPhish set under Eq. (4), and saves the winner into <code>model_pipeline.joblib</code>. Supporting helper endpoints (<code>GET /api/dataset/info</code>, <code>GET /api/dataset/sample-csv</code>, <code>GET /api/correlate/sample</code>, <code>GET /health</code>) serve inside a lightweight <code>python:3.12-slim</code> Docker image.</p>

        <p>Pairing fast URL filters with signed attributions and alert linking raises simulated attack recovery above <strong>98% mean recall</strong> while muting benign clutter. Keeping vector extraction completely in memory lets all six models—depth-15 Random Forest and Extra Trees (100 trees), depth-12 Decision Tree, Logistic Regression (<code>max_iter=1000</code>), calibrated Linear SVC, and Gaussian NB over 75%/25% stratified splits—answer queries in 0.0001–0.0377 ms each (Table IV). Our twin testbeds also draw a clear line between data regimes: Gaussian NB shines when lexical phishing patterns follow tight templates (1.44 KB, 0.0008 ms), yet Random Forest dominates real HTTPS cloud feeds (99.72% clean, 90.00% OpenPhish OOD).</p>

        <h3>B. Limitations &amp; Threats to Validity</h3>
        <p>Several caveats matter when interpreting these numbers. First, hitting 100.00% OOD recall on synthetic templates relies on strong lexical separation; once attackers blend real TLS certificates onto shared cloud hosts in live OpenPhish streams, clean-trained Random Forest drops to 90.00%. Second, Table VII exposes genuine fragility under extreme URL stuffing: bogus query injections and link shorteners pull both un-augmented models down toward 50.0% until adversarial examples join the training batch. Third, Table VI measures simulated ATT&amp;CK traces rather than live enterprise firewall logs, leaving LANL or CICIDS replay testing as next work. Last, pure string inspection sees nothing behind compromised domains that silently HTTP-redirect after click.</p>

        <h2>VI. Conclusion &amp; Future Work</h2>
        <p>We built and verified an open Phishing URL Detection and Multi-Stage Cyber Threat Correlation System uniting a DNS-free 26-feature parser, six fast classifiers, signed log-odds XAI, and temporal graph alert linking. Across synthetic and 10,080-URL web datasets, composite selection achieves 0.0008–0.0114 ms scoring and 90.00%–100.00% OOD detection, while temporal graph correlation brings simulated multi-stage recovery to 96.8%–99.5%. Next steps focus on adversarial query training mixes, cautious HTTP redirect unwrapping, and testing GNN scorers against public enterprise SIEM datasets.</p>

        <h2>References</h2>
        <div class="references">
            <p>[1] O. K. Sahingoz, E. Buber, O. Demir, and B. Diri, "Machine learning based phishing detection from URLs," <em>Expert Systems with Applications</em>, vol. 117, pp. 345–357, Mar. 2019, doi: 10.1016/j.eswa.2018.09.029.</p>
            <p>[2] I. Kotenko, D. Gaifulina, and I. Zelichenok, "Systematic literature review of security event correlation methods," <em>IEEE Access</em>, vol. 10, pp. 43387–43420, 2022, doi: 10.1109/ACCESS.2022.3168976.</p>
            <p>[3] S. U. Shaukat, S. Khan, and S. Parkinson, "Event log correlation for multi-step attack detection," <em>Security and Privacy</em>, Jan. 2026, doi: 10.1002/spy2.70151.</p>
            <p>[4] A. V. Fedorchenko, D. S. Levshun, A. A. Chechulin, and I. V. Kotenko, "An analysis of security event correlation techniques in SIEM-systems. Part 1," <em>Trudy SPIIRAN</em>, vol. 47, pp. 5–27, 2016.</p>
            <p>[5] A. V. Fedorchenko, D. S. Levshun, A. A. Chechulin, and I. V. Kotenko, "An analysis of security event correlation techniques in SIEM-systems. Part 2," <em>Trudy SPIIRAN</em>, vol. 48, pp. 5–26, 2016.</p>
            <p>[6] K. Koo, D. Moon, J.-H. Huh, S.-H. Jung, and H. Lee, "Attack graph generation with machine learning for network security," <em>Electronics</em>, vol. 11, no. 9, Art. no. 1332, May 2022, doi: 10.3390/electronics11091332.</p>
            <p>[7] S. Mishra, W. B. Alotaibi, M. Alshehri, and S. Saxena, "Cyber-attacks visualisation and prediction in complex multi-stage network," <em>Int. J. Comput. Appl. Technol.</em>, vol. 68, no. 4, pp. 345–356, 2022.</p>
            <p>[8] Z. Li, J. Zeng, Y. Chen, and Z. Liang, "AttacKG: Constructing technique knowledge graph from cyber threat intelligence reports," in <em>Proc. Eur. Symp. Res. Comput. Secur. (ESORICS)</em>, 2022, pp. 589–609 (arXiv:2111.07093).</p>
            <p>[9] E. Gilliard, J. Liu, and A. A. Aliyu, "Knowledge graph reasoning for cyber attack detection," <em>IET Communications</em>, 2024.</p>
            <p>[10] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 30, pp. 4765–4774, 2017.</p>
            <p>[11] B. Lim, R. Huerta, A. Sotelo, A. Quintela, and P. Kumar, "EXPLICATE: Enhancing phishing detection through explainable AI and LLM-powered interpretability," <em>arXiv preprint arXiv:2503.20796</em>, Mar. 2025.</p>
            <p>[12] X. Xiang, C. Ma, L. Zeng, W. Feng, Y. Xie, and Z. Gu, "Uncovering multi-step attacks with threat knowledge graph reasoning," <em>Security and Safety</em>, 2025, doi: 10.1051/sands/2024019.</p>
            <p>[13] N. K. Dora, S. K. Tetarave, R. Sahay, M. Singh, and X. Li, "Explainable machine learning for phishing detection on heterogeneous datasets with MCP-enabled deployment," <em>arXiv preprint arXiv:2605.17891</em>, May 2026.</p>
        </div>
    </div>
</body>
</html>"""

    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(html_paper)

    cmd = [
        CHROME_PATH,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--user-data-dir=/tmp/chrome_pdf_profile",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT,
    ]
    subprocess.run(cmd, check=True)
    reader = pypdf.PdfReader(PDF_OUT)
    print(f"Generated PDF: {PDF_OUT}")
    print(f"Total Pages: {len(reader.pages)}")


if __name__ == "__main__":
    build_paper()
