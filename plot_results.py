"""
plot_results.py - Result plots for the hybrid GCN-GRU model trained with SolidFL

Generates 14 plots:
1. Overall Actual vs Predicted (scatter)
2. Per Pathogen: Actual vs Predicted (7 subplots)
3. Per Breed: Actual vs Predicted (6 subplots)
4. Per SampleType: Actual vs Predicted (6 subplots)
5. Per DiagnosticTest: Actual vs Predicted (3 subplots)
6. Per Country: Actual vs Predicted (4 subplots)
7. Time Series: Overall Actual vs Predicted
8. Time Series: Per Pathogen (7 subplots)
9. Time Series: Per Breed (6 subplots)
10. Time Series: Per SampleType (6 subplots)
11. Time Series: Per DiagnosticTest (3 subplots)
12. Time Series: Per Country (4 subplots)
13. Error Distribution Combined (6 subplots: overall + by each category)
14. Training History (Loss curves with early stopping marker)

Updated for Federated Learning outputs from fl_outputs/global/

Author: Saba Noor
Date: 2025-12-10
Updated: 2025-12-22 (FL version)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

BASE_DIR = Path(__file__).parent
# Updated for Federated Learning: read from fl_outputs/global/
OUTPUT_DIR = BASE_DIR / 'fl_outputs' / 'global'
PLOTS_DIR = OUTPUT_DIR / 'plots'

# Create plots directory
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("SOLIDFL GCN-GRU RESULT PLOTS - 14 PLOTS")
print("=" * 80)

# ============================================================================
# Load Data
# ============================================================================

print("\n[Step 1] Loading test predictions...")

# Load test predictions (FL version)
predictions_df = pd.read_csv(OUTPUT_DIR / 'test_predictions_fl.csv')

print(f"  Loaded {len(predictions_df):,} test predictions")
print(f"  Columns: {list(predictions_df.columns)}")

# Convert the positive sample rate to percentage if needed
if predictions_df['true_prevalence'].max() <= 1:
    predictions_df['true_prevalence'] = predictions_df['true_prevalence'] * 100
    predictions_df['predicted_prevalence'] = predictions_df['predicted_prevalence'] * 100

# Calculate error
predictions_df['error'] = predictions_df['predicted_prevalence'] - predictions_df['true_prevalence']
predictions_df['abs_error'] = np.abs(predictions_df['error'])

# Parse YearMonth
predictions_df['YearMonth'] = pd.to_datetime(predictions_df['YearMonth'])

print(f"  Date range: {predictions_df['YearMonth'].min()} to {predictions_df['YearMonth'].max()}")
print(f"  Countries: {predictions_df['Country'].nunique()}")
print(f"  Pathogens: {predictions_df['Pathogen'].nunique()}")

# Get unique values for each category
pathogens = sorted(predictions_df['Pathogen'].unique())
countries = sorted(predictions_df['Country'].unique())
breeds = sorted(predictions_df['Breed'].unique()) if 'Breed' in predictions_df.columns else []
sample_types = sorted(predictions_df['SampleType'].unique()) if 'SampleType' in predictions_df.columns else []
diagnostic_tests = sorted(predictions_df['DiagnosticTest'].unique()) if 'DiagnosticTest' in predictions_df.columns else []

print(f"  Breeds: {len(breeds)}")
print(f"  SampleTypes: {len(sample_types)}")
print(f"  DiagnosticTests: {len(diagnostic_tests)}")

# ============================================================================
# Helper Functions
# ============================================================================

def calculate_metrics(y_true, y_pred):
    """Calculate R², MAE, RMSE"""
    if len(y_true) < 2:
        return 0, 0, 0
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, mae, rmse


def create_scatter_subplot(ax, y_true, y_pred, title, color='steelblue'):
    """Create a scatter subplot with identity line and metrics"""
    if len(y_true) == 0:
        ax.set_visible(False)
        return None

    ax.scatter(y_true, y_pred, alpha=0.6, s=40, c=color, edgecolors='none')

    # Identity line
    max_val = max(y_true.max(), y_pred.max()) * 1.1
    min_val = min(0, y_true.min(), y_pred.min())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)

    # Metrics
    r2, mae, rmse = calculate_metrics(y_true, y_pred)

    ax.set_xlabel('Actual (%)')
    ax.set_ylabel('Predicted (%)')
    ax.set_title(f'{title}\nR²={r2:.3f}, MAE={mae:.2f}%, RMSE={rmse:.2f}%, n={len(y_true)}')

    return {'name': title, 'samples': len(y_true), 'R2': r2, 'MAE': mae, 'RMSE': rmse}


def create_time_series_subplot(ax, df_subset, title, show_legend=True):
    """Create a time series subplot"""
    if len(df_subset) == 0:
        ax.set_visible(False)
        return

    time_agg = df_subset.groupby('YearMonth').agg({
        'true_prevalence': 'mean',
        'predicted_prevalence': 'mean'
    }).reset_index()

    ax.plot(time_agg['YearMonth'], time_agg['true_prevalence'],
            'b-', linewidth=2, marker='o', markersize=4, label='Actual')
    ax.plot(time_agg['YearMonth'], time_agg['predicted_prevalence'],
            'r--', linewidth=2, marker='s', markersize=4, label='Predicted')
    ax.fill_between(time_agg['YearMonth'],
                    time_agg['true_prevalence'],
                    time_agg['predicted_prevalence'],
                    alpha=0.2, color='gray')

    ax.set_xlabel('Date')
    ax.set_ylabel('Positive Sample Rate (%)')
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=45)
    if show_legend:
        ax.legend(loc='upper right', fontsize=8)


def create_category_plots(df, category_col, categories, plot_num, plot_type, suptitle):
    """Generic function to create per-category plots (scatter or time series)"""
    n_cats = len(categories)
    if n_cats == 0:
        print(f"  [SKIP] {category_col} column not found or empty")
        return []

    # Determine grid size
    if n_cats <= 3:
        n_cols, n_rows = n_cats, 1
    elif n_cats <= 4:
        n_cols, n_rows = 2, 2
    elif n_cats <= 6:
        n_cols, n_rows = 3, 2
    elif n_cats <= 9:
        n_cols, n_rows = 3, 3
    else:
        n_cols = 4
        n_rows = (n_cats + n_cols - 1) // n_cols

    fig_height = 4 * n_rows
    fig_width = 5 * n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    metrics_list = []
    colors = plt.cm.tab10(np.linspace(0, 1, n_cats))

    for i, cat in enumerate(categories):
        ax = axes[i]
        subset = df[df[category_col] == cat]

        if plot_type == 'scatter':
            result = create_scatter_subplot(
                ax,
                subset['true_prevalence'].values,
                subset['predicted_prevalence'].values,
                cat,
                color=colors[i]
            )
            if result:
                metrics_list.append(result)
        elif plot_type == 'time_series':
            create_time_series_subplot(ax, subset, cat)

    # Hide empty subplots
    for i in range(n_cats, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    return metrics_list


# ============================================================================
# Plot 1: Overall Actual vs Predicted
# ============================================================================

print("\n[Plot 1] Overall Actual vs Predicted...")

fig, ax = plt.subplots(figsize=(10, 10))

y_true = predictions_df['true_prevalence']
y_pred = predictions_df['predicted_prevalence']

# Scatter plot
scatter = ax.scatter(y_true, y_pred, alpha=0.5, s=30, c='steelblue', edgecolors='none')

# Identity line
max_val = max(y_true.max(), y_pred.max()) * 1.1
ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.7, linewidth=2, label='Perfect Prediction')
ax.set_xlim(0, max_val)
ax.set_ylim(0, max_val)

# Metrics
r2, mae, rmse = calculate_metrics(y_true, y_pred)

# Labels and title
ax.set_xlabel('Actual Positive Sample Rate (%)', fontsize=14)
ax.set_ylabel('Predicted Positive Sample Rate (%)', fontsize=14)
ax.set_title(f'SolidFL GCN-GRU: Actual vs Predicted Positive Sample Rate\n(Test Set: {len(predictions_df):,} samples)', fontsize=16)

# Metrics text box
textstr = f'R² = {r2:.4f}\nMAE = {mae:.2f}%\nRMSE = {rmse:.2f}%'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=props)

ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(PLOTS_DIR / '1_overall_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 1_overall_actual_vs_predicted.png")

# ============================================================================
# Plot 2: Per Pathogen - Actual vs Predicted
# ============================================================================

print("\n[Plot 2] Per Pathogen Actual vs Predicted...")

pathogen_metrics = create_category_plots(
    predictions_df, 'Pathogen', pathogens, 2, 'scatter',
    'Actual vs Predicted Positive Sample Rate by Pathogen'
)
plt.savefig(PLOTS_DIR / '2_per_pathogen_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 2_per_pathogen_actual_vs_predicted.png")

# ============================================================================
# Plot 3: Per Breed - Actual vs Predicted
# ============================================================================

print("\n[Plot 3] Per Breed Actual vs Predicted...")

if breeds:
    breed_metrics = create_category_plots(
        predictions_df, 'Breed', breeds, 3, 'scatter',
        'Actual vs Predicted Positive Sample Rate by Breed'
    )
    plt.savefig(PLOTS_DIR / '3_per_breed_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 3_per_breed_actual_vs_predicted.png")
else:
    breed_metrics = []
    print("  [SKIP] Breed column not found")

# ============================================================================
# Plot 4: Per SampleType - Actual vs Predicted
# ============================================================================

print("\n[Plot 4] Per SampleType Actual vs Predicted...")

if sample_types:
    sampletype_metrics = create_category_plots(
        predictions_df, 'SampleType', sample_types, 4, 'scatter',
        'Actual vs Predicted Positive Sample Rate by Sample Type'
    )
    plt.savefig(PLOTS_DIR / '4_per_sampletype_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 4_per_sampletype_actual_vs_predicted.png")
else:
    sampletype_metrics = []
    print("  [SKIP] SampleType column not found")

# ============================================================================
# Plot 5: Per DiagnosticTest - Actual vs Predicted
# ============================================================================

print("\n[Plot 5] Per DiagnosticTest Actual vs Predicted...")

if diagnostic_tests:
    diagnostictest_metrics = create_category_plots(
        predictions_df, 'DiagnosticTest', diagnostic_tests, 5, 'scatter',
        'Actual vs Predicted Positive Sample Rate by Diagnostic Test'
    )
    plt.savefig(PLOTS_DIR / '5_per_diagnostictest_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 5_per_diagnostictest_actual_vs_predicted.png")
else:
    diagnostictest_metrics = []
    print("  [SKIP] DiagnosticTest column not found")

# ============================================================================
# Plot 6: Per Country - Actual vs Predicted
# ============================================================================

print("\n[Plot 6] Per Country Actual vs Predicted...")

country_metrics = create_category_plots(
    predictions_df, 'Country', countries, 6, 'scatter',
    'Actual vs Predicted Positive Sample Rate by Country'
)
plt.savefig(PLOTS_DIR / '6_per_country_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 6_per_country_actual_vs_predicted.png")

# ============================================================================
# Plot 7: Time Series - Overall
# ============================================================================

print("\n[Plot 7] Time Series Overall...")

fig, ax = plt.subplots(figsize=(14, 6))

time_agg = predictions_df.groupby('YearMonth').agg({
    'true_prevalence': 'mean',
    'predicted_prevalence': 'mean'
}).reset_index()

ax.plot(time_agg['YearMonth'], time_agg['true_prevalence'],
        'b-', linewidth=2.5, marker='o', markersize=6, label='Actual')
ax.plot(time_agg['YearMonth'], time_agg['predicted_prevalence'],
        'r--', linewidth=2.5, marker='s', markersize=6, label='Predicted')
ax.fill_between(time_agg['YearMonth'],
                time_agg['true_prevalence'],
                time_agg['predicted_prevalence'],
                alpha=0.3, color='gray')

ax.set_xlabel('Date', fontsize=14)
ax.set_ylabel('Average Positive Sample Rate (%)', fontsize=14)
ax.set_title('Overall: Actual vs Predicted Positive Sample Rate Over Time', fontsize=16)
ax.legend(loc='upper right', fontsize=12)
ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(PLOTS_DIR / '7_time_series_overall.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 7_time_series_overall.png")

# ============================================================================
# Plot 8: Time Series - Per Pathogen
# ============================================================================

print("\n[Plot 8] Time Series Per Pathogen...")

create_category_plots(
    predictions_df, 'Pathogen', pathogens, 8, 'time_series',
    'Time Series: Actual vs Predicted by Pathogen'
)
plt.savefig(PLOTS_DIR / '8_time_series_per_pathogen.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 8_time_series_per_pathogen.png")

# ============================================================================
# Plot 9: Time Series - Per Breed
# ============================================================================

print("\n[Plot 9] Time Series Per Breed...")

if breeds:
    create_category_plots(
        predictions_df, 'Breed', breeds, 9, 'time_series',
        'Time Series: Actual vs Predicted by Breed'
    )
    plt.savefig(PLOTS_DIR / '9_time_series_per_breed.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 9_time_series_per_breed.png")
else:
    print("  [SKIP] Breed column not found")

# ============================================================================
# Plot 10: Time Series - Per SampleType
# ============================================================================

print("\n[Plot 10] Time Series Per SampleType...")

if sample_types:
    create_category_plots(
        predictions_df, 'SampleType', sample_types, 10, 'time_series',
        'Time Series: Actual vs Predicted by Sample Type'
    )
    plt.savefig(PLOTS_DIR / '10_time_series_per_sampletype.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 10_time_series_per_sampletype.png")
else:
    print("  [SKIP] SampleType column not found")

# ============================================================================
# Plot 11: Time Series - Per DiagnosticTest
# ============================================================================

print("\n[Plot 11] Time Series Per DiagnosticTest...")

if diagnostic_tests:
    create_category_plots(
        predictions_df, 'DiagnosticTest', diagnostic_tests, 11, 'time_series',
        'Time Series: Actual vs Predicted by Diagnostic Test'
    )
    plt.savefig(PLOTS_DIR / '11_time_series_per_diagnostictest.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 11_time_series_per_diagnostictest.png")
else:
    print("  [SKIP] DiagnosticTest column not found")

# ============================================================================
# Plot 12: Time Series - Per Country
# ============================================================================

print("\n[Plot 12] Time Series Per Country...")

create_category_plots(
    predictions_df, 'Country', countries, 12, 'time_series',
    'Time Series: Actual vs Predicted by Country'
)
plt.savefig(PLOTS_DIR / '12_time_series_per_country.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 12_time_series_per_country.png")

# ============================================================================
# Plot 13: Error Distribution Combined (6 subplots)
# ============================================================================

print("\n[Plot 13] Error Distribution Combined...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 13a: Overall Error Histogram
ax = axes[0, 0]
ax.hist(predictions_df['error'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
ax.axvline(x=predictions_df['error'].mean(), color='orange', linestyle='-',
           linewidth=2, label=f'Mean={predictions_df["error"].mean():.2f}%')
ax.set_xlabel('Prediction Error (%)', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Overall Error Distribution', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)

# 13b: Error by Pathogen (box plot)
ax = axes[0, 1]
pathogen_errors = [predictions_df[predictions_df['Pathogen'] == p]['error'].values for p in pathogens]
bp = ax.boxplot(pathogen_errors, labels=pathogens, patch_artist=True)
colors_pathogen = plt.cm.Set2(np.linspace(0, 1, len(pathogens)))
for patch, color in zip(bp['boxes'], colors_pathogen):
    patch.set_facecolor(color)
ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
ax.set_xlabel('Pathogen', fontsize=11)
ax.set_ylabel('Error (%)', fontsize=11)
ax.set_title('Error by Pathogen', fontsize=12, fontweight='bold')
ax.tick_params(axis='x', rotation=45)

# 13c: Error by Country (box plot)
ax = axes[0, 2]
country_errors = [predictions_df[predictions_df['Country'] == c]['error'].values for c in countries]
bp = ax.boxplot(country_errors, labels=countries, patch_artist=True)
colors_country = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for patch, color in zip(bp['boxes'], colors_country[:len(countries)]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
ax.set_xlabel('Country', fontsize=11)
ax.set_ylabel('Error (%)', fontsize=11)
ax.set_title('Error by Country', fontsize=12, fontweight='bold')

# 13d: Error by Breed (box plot)
ax = axes[1, 0]
if breeds:
    breed_errors = [predictions_df[predictions_df['Breed'] == b]['error'].values for b in breeds]
    bp = ax.boxplot(breed_errors, labels=breeds, patch_artist=True)
    colors_breed = plt.cm.Pastel1(np.linspace(0, 1, len(breeds)))
    for patch, color in zip(bp['boxes'], colors_breed):
        patch.set_facecolor(color)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('Breed', fontsize=11)
    ax.set_ylabel('Error (%)', fontsize=11)
    ax.set_title('Error by Breed', fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
else:
    ax.text(0.5, 0.5, 'Breed data not available', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Error by Breed', fontsize=12, fontweight='bold')

# 13e: Error by SampleType (box plot)
ax = axes[1, 1]
if sample_types:
    sampletype_errors = [predictions_df[predictions_df['SampleType'] == s]['error'].values for s in sample_types]
    bp = ax.boxplot(sampletype_errors, labels=sample_types, patch_artist=True)
    colors_st = plt.cm.Set3(np.linspace(0, 1, len(sample_types)))
    for patch, color in zip(bp['boxes'], colors_st):
        patch.set_facecolor(color)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('Sample Type', fontsize=11)
    ax.set_ylabel('Error (%)', fontsize=11)
    ax.set_title('Error by Sample Type', fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
else:
    ax.text(0.5, 0.5, 'SampleType data not available', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Error by Sample Type', fontsize=12, fontweight='bold')

# 13f: Error by DiagnosticTest (box plot)
ax = axes[1, 2]
if diagnostic_tests:
    dt_errors = [predictions_df[predictions_df['DiagnosticTest'] == d]['error'].values for d in diagnostic_tests]
    bp = ax.boxplot(dt_errors, labels=diagnostic_tests, patch_artist=True)
    colors_dt = ['#e41a1c', '#377eb8', '#4daf4a']
    for patch, color in zip(bp['boxes'], colors_dt[:len(diagnostic_tests)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('Diagnostic Test', fontsize=11)
    ax.set_ylabel('Error (%)', fontsize=11)
    ax.set_title('Error by Diagnostic Test', fontsize=12, fontweight='bold')
else:
    ax.text(0.5, 0.5, 'DiagnosticTest data not available', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Error by Diagnostic Test', fontsize=12, fontweight='bold')

plt.suptitle('Error Distribution Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(PLOTS_DIR / '13_error_distribution_combined.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  [OK] Saved: 13_error_distribution_combined.png")

# ============================================================================
# Save Metrics Tables
# ============================================================================

print("\n[Step 14] Saving metrics tables...")

# Overall metrics
overall_r2, overall_mae, overall_rmse = calculate_metrics(
    predictions_df['true_prevalence'],
    predictions_df['predicted_prevalence']
)

# Save pathogen metrics
if pathogen_metrics:
    pathogen_metrics_df = pd.DataFrame(pathogen_metrics)
    pathogen_metrics_df = pathogen_metrics_df.sort_values('R2', ascending=False)
    pathogen_metrics_df.to_csv(PLOTS_DIR / 'metrics_per_pathogen.csv', index=False)
    print(f"  [OK] Saved: metrics_per_pathogen.csv")

# Save country metrics
if country_metrics:
    country_metrics_df = pd.DataFrame(country_metrics)
    country_metrics_df = country_metrics_df.sort_values('R2', ascending=False)
    country_metrics_df.to_csv(PLOTS_DIR / 'metrics_per_country.csv', index=False)
    print(f"  [OK] Saved: metrics_per_country.csv")

# Save breed metrics
if breed_metrics:
    breed_metrics_df = pd.DataFrame(breed_metrics)
    breed_metrics_df = breed_metrics_df.sort_values('R2', ascending=False)
    breed_metrics_df.to_csv(PLOTS_DIR / 'metrics_per_breed.csv', index=False)
    print(f"  [OK] Saved: metrics_per_breed.csv")

# Save sampletype metrics
if sampletype_metrics:
    sampletype_metrics_df = pd.DataFrame(sampletype_metrics)
    sampletype_metrics_df = sampletype_metrics_df.sort_values('R2', ascending=False)
    sampletype_metrics_df.to_csv(PLOTS_DIR / 'metrics_per_sampletype.csv', index=False)
    print(f"  [OK] Saved: metrics_per_sampletype.csv")

# Save diagnostictest metrics
if diagnostictest_metrics:
    diagnostictest_metrics_df = pd.DataFrame(diagnostictest_metrics)
    diagnostictest_metrics_df = diagnostictest_metrics_df.sort_values('R2', ascending=False)
    diagnostictest_metrics_df.to_csv(PLOTS_DIR / 'metrics_per_diagnostictest.csv', index=False)
    print(f"  [OK] Saved: metrics_per_diagnostictest.csv")

# ============================================================================
# PLOT 14: Training History (Loss Curves with Early Stopping)
# ============================================================================

print("\n[Plot 14] Generating training history plot with early stopping marker...")

# Load training history
history_file = OUTPUT_DIR / 'training_history_data.pkl'
if history_file.exists():
    with open(history_file, 'rb') as f:
        history_data = pickle.load(f)

    epochs = range(1, len(history_data['train_loss']) + 1)
    best_epoch = history_data['best_epoch']

    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Subplot 1: Loss curves (FL only tracks global validation loss)
    axes[0].plot(epochs, history_data['val_loss'], 'g-', label='Global Validation Loss', linewidth=2, alpha=0.8)
    axes[0].axvline(x=best_epoch, color='red', linestyle='--', linewidth=2, alpha=0.7,
                    label=f'Early Stopping (Round {best_epoch})')
    axes[0].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Huber Loss', fontsize=12, fontweight='bold')
    axes[0].set_title('Global Validation Loss\n(Federated Learning GCN-GRU)', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right', fontsize=11)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].set_xlim(1, len(epochs))

    # Add annotation for best epoch
    min_val_loss = min(history_data['val_loss'])
    axes[0].annotate(f'Best: {min_val_loss:.6f}',
                     xy=(best_epoch, min_val_loss),
                     xytext=(best_epoch + 5, min_val_loss * 1.5),
                     arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                     fontsize=10, color='red', fontweight='bold')

    # Subplot 2: Validation R² curve
    axes[1].plot(epochs, history_data['val_r2'], 'purple', label='Validation R²', linewidth=2, alpha=0.8)
    axes[1].axvline(x=best_epoch, color='red', linestyle='--', linewidth=2, alpha=0.7,
                    label=f'Early Stopping (Round {best_epoch})')
    axes[1].axhline(y=history_data['best_val_r2'], color='orange', linestyle=':', linewidth=1.5,
                    alpha=0.6, label=f'Best R² = {history_data["best_val_r2"]:.4f}')
    axes[1].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('R² Score', fontsize=12, fontweight='bold')
    axes[1].set_title('Global Validation R² Score\n(Federated Learning with LHO Ontology)', fontsize=14, fontweight='bold')
    axes[1].legend(loc='lower right', fontsize=11)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].set_xlim(1, len(epochs))
    axes[1].set_ylim(min(history_data['val_r2']) - 0.01, 1.0)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '14_training_history_early_stopping.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: 14_training_history_early_stopping.png")
    plt.close()
else:
    print(f"  [WARNING] Training history file not found: {history_file}")
    print(f"  [INFO] Run train.py first to generate training history data.")

# ============================================================================
# Print Summary
# ============================================================================

print("\n" + "=" * 80)
print("VISUALIZATION COMPLETE - 14 PLOTS GENERATED")
print("=" * 80)

print(f"\n[Overall Test Set Metrics]")
print(f"  Samples: {len(predictions_df):,}")
print(f"  R²:      {overall_r2:.4f}")
print(f"  MAE:     {overall_mae:.2f}%")
print(f"  RMSE:    {overall_rmse:.2f}%")

print(f"\n[Plots Generated]")
print(f"  Actual vs Predicted (6 plots):")
print(f"    1. Overall")
print(f"    2. Per Pathogen ({len(pathogens)} subplots)")
print(f"    3. Per Breed ({len(breeds)} subplots)")
print(f"    4. Per SampleType ({len(sample_types)} subplots)")
print(f"    5. Per DiagnosticTest ({len(diagnostic_tests)} subplots)")
print(f"    6. Per Country ({len(countries)} subplots)")
print(f"\n  Time Series (6 plots):")
print(f"    7. Overall")
print(f"    8. Per Pathogen")
print(f"    9. Per Breed")
print(f"   10. Per SampleType")
print(f"   11. Per DiagnosticTest")
print(f"   12. Per Country")
print(f"\n  Error Distribution (1 combined plot):")
print(f"   13. Combined (6 subplots: Overall, Pathogen, Country, Breed, SampleType, DiagnosticTest)")
print(f"\n  Training History (1 plot):")
print(f"   14. Loss Curves with Early Stopping Marker")

print(f"\nAll files saved in: {PLOTS_DIR}")
print("=" * 80)
