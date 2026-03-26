#!/usr/bin/env python3
"""
Visualization tool for WMMA benchmark results.
Reads benchmark_results.csv and generates performance plots.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

def load_benchmark_data(csv_file="benchmark_results.csv"):
    """Load benchmark data from CSV file."""
    if not os.path.exists(csv_file):
        print(f"Error: CSV file '{csv_file}' not found.")
        print("Run the benchmark first: ./scripts/run_benchmarks")
        sys.exit(1)

    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} benchmarks from {csv_file}")
    return df

def plot_throughput_by_datatype(df):
    """Plot throughput by data type."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Group by data type
    data_type_groups = df.groupby('Data Type')

    # Plot 1: Average throughput by data type
    throughput_by_type = data_type_groups['Throughput (ops/cycle)'].mean()
    colors = plt.cm.Set3(np.arange(len(throughput_by_type)))

    axes[0].bar(throughput_by_type.index, throughput_by_type.values, color=colors)
    axes[0].set_title('Average Throughput by Data Type')
    axes[0].set_ylabel('Throughput (ops/cycle)')
    axes[0].set_xlabel('Data Type')
    axes[0].grid(True, alpha=0.3)

    # Add value labels on bars
    for i, v in enumerate(throughput_by_type.values):
        axes[0].text(i, v + 0.001, f'{v:.3f}', ha='center', va='bottom')

    # Plot 2: Throughput vs matrix size for each data type
    for data_type in df['Data Type'].unique():
        type_data = df[df['Data Type'] == data_type]
        axes[1].scatter(type_data['Matrix Size'], type_data['Throughput (ops/cycle)'],
                       label=data_type, s=100, alpha=0.7)

    axes[1].set_title('Throughput vs Matrix Size')
    axes[1].set_ylabel('Throughput (ops/cycle)')
    axes[1].set_xlabel('Matrix Size')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('throughput_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved throughput_analysis.png")

def plot_utilization_analysis(df):
    """Plot utilization analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Utilization by precision mode
    precision_groups = df.groupby('Precision')
    utilization_by_precision = precision_groups['Utilization (%)'].mean()

    colors = plt.cm.Pastel1(np.arange(len(utilization_by_precision)))
    axes[0, 0].bar(utilization_by_precision.index, utilization_by_precision.values, color=colors)
    axes[0, 0].set_title('Average Utilization by Precision Mode')
    axes[0, 0].set_ylabel('Utilization (%)')
    axes[0, 0].grid(True, alpha=0.3)

    for i, v in enumerate(utilization_by_precision.values):
        axes[0, 0].text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')

    # Plot 2: Utilization vs throughput
    scatter = axes[0, 1].scatter(df['Throughput (ops/cycle)'], df['Utilization (%)'],
                                c=df['Total Cycles'], cmap='viridis', s=100, alpha=0.7)
    axes[0, 1].set_title('Utilization vs Throughput')
    axes[0, 1].set_xlabel('Throughput (ops/cycle)')
    axes[0, 1].set_ylabel('Utilization (%)')
    axes[0, 1].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[0, 1], label='Total Cycles')

    # Plot 3: Memory bandwidth analysis
    axes[1, 0].scatter(df['Matrix Size'], df['Memory Bandwidth (Gbps)'],
                      c=df['Data Type'].astype('category').cat.codes, cmap='tab10', s=100, alpha=0.7)
    axes[1, 0].set_title('Memory Bandwidth vs Matrix Size')
    axes[1, 0].set_xlabel('Matrix Size')
    axes[1, 0].set_ylabel('Memory Bandwidth (Gbps)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(axis='x', rotation=45)

    # Create custom legend for data types
    from matplotlib.lines import Line2D
    data_types = df['Data Type'].unique()
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                             markerfacecolor=plt.cm.tab10(i/len(data_types)),
                             markersize=10, label=dt) for i, dt in enumerate(data_types)]
    axes[1, 0].legend(handles=legend_elements, title='Data Type')

    # Plot 4: Bank conflicts and pipeline stalls
    x = np.arange(len(df))
    width = 0.35

    axes[1, 1].bar(x - width/2, df['Bank Conflicts'], width, label='Bank Conflicts', alpha=0.7)
    axes[1, 1].bar(x + width/2, df['Pipeline Stalls'], width, label='Pipeline Stalls', alpha=0.7)
    axes[1, 1].set_title('Bank Conflicts and Pipeline Stalls')
    axes[1, 1].set_xlabel('Benchmark Index')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(df['Benchmark'].str[:15], rotation=45, ha='right')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('utilization_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved utilization_analysis.png")

def plot_performance_tradeoffs(df):
    """Plot performance trade-off analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: Cycle analysis
    cycle_metrics = ['Min Cycles', 'Max Cycles', 'Median Cycles']
    cycle_data = df[cycle_metrics].mean()

    colors = plt.cm.Set2(np.arange(len(cycle_metrics)))
    axes[0].bar(cycle_metrics, cycle_data.values, color=colors)
    axes[0].set_title('Average Cycle Metrics')
    axes[0].set_ylabel('Cycles')
    axes[0].grid(True, alpha=0.3)

    for i, v in enumerate(cycle_data.values):
        axes[0].text(i, v + 0.5, f'{v:.1f}', ha='center', va='bottom')

    # Plot 2: Performance vs complexity (matrix size)
    # Calculate approximate FLOPs/operation: 2 * m * n * k
    df['Approx FLOPs'] = 2 * df['Matrix Size'].str.extract(r'(\d+)x(\d+)x(\d+)').astype(int).prod(axis=1)

    axes[1].scatter(df['Approx FLOPs'], df['Throughput (ops/cycle)'],
                   c=df['Utilization (%)'], cmap='plasma', s=100, alpha=0.7)
    axes[1].set_title('Throughput vs Computational Complexity')
    axes[1].set_xlabel('Approximate FLOPs per Operation')
    axes[1].set_ylabel('Throughput (ops/cycle)')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xscale('log')
    plt.colorbar(axes[1].collections[0], ax=axes[1], label='Utilization (%)')

    # Plot 3: Efficiency analysis (throughput per FLOP)
    df['Efficiency'] = df['Throughput (ops/cycle)'] / df['Approx FLOPs'] * 1e6  # Scale for readability

    efficiency_by_type = df.groupby('Data Type')['Efficiency'].mean().sort_values()

    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(efficiency_by_type)))
    axes[2].barh(efficiency_by_type.index, efficiency_by_type.values, color=colors)
    axes[2].set_title('Computational Efficiency by Data Type')
    axes[2].set_xlabel('Efficiency (Throughput / FLOPs * 1e6)')
    axes[2].grid(True, alpha=0.3)

    for i, v in enumerate(efficiency_by_type.values):
        axes[2].text(v + 0.0001, i, f'{v:.4f}', va='center')

    plt.tight_layout()
    plt.savefig('performance_tradeoffs.png', dpi=150, bbox_inches='tight')
    print("Saved performance_tradeoffs.png")

def generate_html_report(df):
    """Generate an HTML report with embedded plots and statistics."""
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>WMMA Benchmark Analysis Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .summary {{ background-color: #f5f5f5; padding: 20px; border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .plot {{ margin: 20px 0; text-align: center; }}
        img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
    </style>
</head>
<body>
    <h1>WMMA Architecture Benchmark Analysis Report</h1>

    <div class="summary">
        <h2>Summary</h2>
        <p>Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p>Total benchmarks: {len(df)}</p>
        <p>Data types: {', '.join(df['Data Type'].unique())}</p>
        <p>Precision modes: {', '.join(df['Precision'].unique())}</p>
    </div>

    <h2>Performance Statistics</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Average</th>
            <th>Minimum</th>
            <th>Maximum</th>
            <th>Std Dev</th>
        </tr>
"""

    metrics = ['Throughput (ops/cycle)', 'Utilization (%)', 'Memory Bandwidth (Gbps)',
               'Bank Conflicts', 'Pipeline Stalls', 'Total Cycles']

    for metric in metrics:
        html_content += f"""
        <tr>
            <td>{metric}</td>
            <td>{df[metric].mean():.3f}</td>
            <td>{df[metric].min():.3f}</td>
            <td>{df[metric].max():.3f}</td>
            <td>{df[metric].std():.3f}</td>
        </tr>"""

    html_content += """
    </table>

    <h2>Top Performers by Throughput</h2>
    <table>
        <tr>
            <th>Benchmark</th>
            <th>Data Type</th>
            <th>Matrix Size</th>
            <th>Throughput (ops/cycle)</th>
            <th>Utilization (%)</th>
        </tr>
"""

    top_throughput = df.nlargest(5, 'Throughput (ops/cycle)')
    for _, row in top_throughput.iterrows():
        html_content += f"""
        <tr>
            <td>{row['Benchmark']}</td>
            <td>{row['Data Type']}</td>
            <td>{row['Matrix Size']}</td>
            <td>{row['Throughput (ops/cycle)']:.3f}</td>
            <td>{row['Utilization (%)']:.1f}</td>
        </tr>"""

    html_content += """
    </table>

    <h2>Visualizations</h2>

    <div class="plot">
        <h3>Throughput Analysis</h3>
        <img src="throughput_analysis.png" alt="Throughput Analysis">
    </div>

    <div class="plot">
        <h3>Utilization Analysis</h3>
        <img src="utilization_analysis.png" alt="Utilization Analysis">
    </div>

    <div class="plot">
        <h3>Performance Trade-offs</h3>
        <img src="performance_tradeoffs.png" alt="Performance Trade-offs">
    </div>

    <h2>Detailed Benchmark Data</h2>
    <table>
        <tr>
"""

    for col in df.columns:
        html_content += f"<th>{col}</th>"

    html_content += "</tr>"

    for _, row in df.iterrows():
        html_content += "<tr>"
        for col in df.columns:
            value = row[col]
            if isinstance(value, float):
                html_content += f"<td>{value:.3f}</td>"
            else:
                html_content += f"<td>{value}</td>"
        html_content += "</tr>"

    html_content += """
    </table>

    <footer>
        <p>Generated by WMMA Architecture Exploration Tool</p>
    </footer>
</body>
</html>
"""

    with open('benchmark_report.html', 'w') as f:
        f.write(html_content)

    print("Generated benchmark_report.html")

def main():
    """Main function."""
    print("=== WMMA Benchmark Visualization Tool ===\n")

    # Load data
    df = load_benchmark_data()

    # Print basic statistics
    print("\nBasic Statistics:")
    print(f"  Number of benchmarks: {len(df)}")
    print(f"  Data types: {', '.join(df['Data Type'].unique())}")
    print(f"  Average throughput: {df['Throughput (ops/cycle)'].mean():.3f} ops/cycle")
    print(f"  Average utilization: {df['Utilization (%)'].mean():.1f}%")
    print(f"  Average memory bandwidth: {df['Memory Bandwidth (Gbps)'].mean():.1f} Gbps")

    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_throughput_by_datatype(df)
    plot_utilization_analysis(df)
    plot_performance_tradeoffs(df)

    # Generate HTML report
    print("\nGenerating HTML report...")
    generate_html_report(df)

    print("\n=== Visualization Complete ===")
    print("Generated files:")
    print("  - throughput_analysis.png")
    print("  - utilization_analysis.png")
    print("  - performance_tradeoffs.png")
    print("  - benchmark_report.html")
    print("\nOpen benchmark_report.html in your browser to view the full report.")

if __name__ == "__main__":
    main()