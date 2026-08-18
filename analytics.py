import matplotlib.pyplot as plt
import seaborn as sns

# Set dark theme for Seaborn plots with solid dark slate backdrops
sns.set_theme(style="darkgrid", palette="deep")
plt.rcParams['font.sans-serif'] = ['Pixelify Sans', 'Gotu', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.edgecolor'] = '#334155'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.facecolor'] = '#1e293b'
plt.rcParams['axes.facecolor'] = '#0f172a'

def plot_correlation_heatmap(df):
    """
    Renders correlation matrix heatmap with a solid dark slate background.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor='#1e293b')
    ax.set_facecolor('#0f172a')
    
    corr = df.corr()
    
    sns.heatmap(
        corr, 
        annot=True, 
        fmt=".2f", 
        cmap="mako", 
        cbar=True,
        linewidths=1.2,
        linecolor="#1e293b",
        ax=ax,
        annot_kws={"size": 9.5, "weight": "bold", "color": "#f8fafc"}
    )
    
    ax.set_title("Student Attributes Correlation Matrix", fontsize=13, pad=14, fontweight="bold", color="#f8fafc")
    plt.xticks(rotation=35, ha='right', fontsize=9.5, color="#cbd5e1")
    plt.yticks(rotation=0, fontsize=9.5, color="#cbd5e1")
    sns.despine(top=True, right=True, left=True, bottom=True)
    plt.tight_layout()
    return fig

def plot_study_vs_performance(df):
    """
    Scatter plot with linear regression trendline for Study Hours vs. Performance.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor='#1e293b')
    ax.set_facecolor('#0f172a')
    
    sns.regplot(
        data=df,
        x="Hours Studied",
        y="Performance Score",
        scatter_kws={"alpha": 0.85, "color": "#38bdf8", "s": 50},
        line_kws={"color": "#facc15", "linewidth": 3.0},
        ax=ax
    )
    
    ax.set_title("Weekly Study Hours vs. Performance Score", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_xlabel("Weekly Study Hours", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.set_ylabel("Performance Score (%)", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    return fig

def plot_sleep_impact(df):
    """
    Boxplot showing Performance Score distribution across Sleep Categories.
    """
    df_copy = df.copy()
    df_copy['Sleep Category'] = df_copy['Sleep Hours'].apply(
        lambda x: '< 6 hrs (Deprived)' if x < 6 else ('6-7.5 hrs (Moderate)' if x <= 7.5 else '7.5-9 hrs (Optimal)')
    )
    
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor='#1e293b')
    ax.set_facecolor('#0f172a')
    
    sns.boxplot(
        data=df_copy,
        x="Sleep Category",
        y="Performance Score",
        hue="Sleep Category",
        legend=False,
        palette=["#f43f5e", "#38bdf8", "#34d399"],
        ax=ax,
        boxprops=dict(alpha=0.9, edgecolor="#f8fafc", linewidth=1.5)
    )
    
    sns.stripplot(
        data=df_copy,
        x="Sleep Category",
        y="Performance Score",
        color="#facc15",
        alpha=0.75,
        jitter=0.2,
        size=5.5,
        ax=ax
    )
    
    ax.set_title("Impact of Sleep Category on Performance", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_xlabel("Sleep Category", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.set_ylabel("Performance Score (%)", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    return fig

def plot_feature_importance(importances):
    """
    Bar plot displaying Machine Learning Feature Importance.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor='#1e293b')
    ax.set_facecolor('#0f172a')
    
    importances_df = importances.reset_index()
    importances_df.columns = ['Feature', 'Importance']
    
    sns.barplot(
        data=importances_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        legend=False,
        palette="Blues_r",
        ax=ax
    )
    
    for p in ax.patches:
        width = p.get_width()
        ax.annotate(
            f"{width:.1%}",
            (width + 0.01, p.get_y() + p.get_height() / 2.),
            ha='left', va='center',
            fontsize=10, fontweight='bold', color='#facc15'
        )
        
    ax.set_title("Machine Learning Feature Importance Breakdown", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_xlabel("Relative Importance Weight", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.set_ylabel("Student Parameter", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    ax.set_xlim(0, max(importances_df['Importance']) * 1.22)
    sns.despine(top=True, right=True)
    plt.tight_layout()
    return fig

def plot_stress_vs_performance(df):
    """
    Lineplot demonstrating average performance drop with increasing stress levels.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor='#1e293b')
    ax.set_facecolor('#0f172a')
    
    sns.lineplot(
        data=df,
        x="Stress Level (1-10)",
        y="Performance Score",
        marker="o",
        color="#f43f5e",
        linewidth=3.0,
        markersize=9.5,
        markerfacecolor="#facc15",
        ax=ax
    )
    
    ax.set_title("Stress Level vs. Average Performance Score", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_xlabel("Self-Reported Stress Level (1-10)", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.set_ylabel("Performance Score (%)", fontsize=10, color="#cbd5e1", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    return fig
