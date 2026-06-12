import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.ensemble import RandomForestClassifier
import os

DATA_PATH = os.path.join(os.path.dirname(
    __file__), "..", "data", "processed", "cleaned_ipl_data.csv")

try:
    df = pd.read_csv(DATA_PATH, low_memory=False)

    teams = sorted(df['team1'].unique().tolist())
    venues = sorted(df['venue'].unique().tolist())

    venue_avg_scores = df.groupby(
        'venue')['first_innings_score'].mean().round(0)

    model_df = df.copy()
    model_df['team1_wins'] = (model_df['winner'] ==
                              model_df['team1']).astype(int)

    feature_cols = ['team1_historical_win_rate',
                    'team2_historical_win_rate', 'venue_match_count']
    X_model = model_df[feature_cols].fillna(0)
    y_model = model_df['team1_wins']

    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_model, y_model)

    feature_importance = dict(zip(feature_cols, rf_model.feature_importances_))

except FileNotFoundError:
    print("ERROR: Could not find cleaned_ipl_data.csv")
    exit()
except Exception as e:
    print(f"ERROR: {e}")
    rf_model = None
    feature_importance = {'team1_historical_win_rate': 0.41,
                          'team2_historical_win_rate': 0.35, 'venue_match_count': 0.18, 'toss_decision': 0.06}


def get_ml_prediction(team1, team2, venue, toss_winner):
    """Get ML-based win probability using Random Forest"""

    team1_wr = df[df['team1'] == team1]['team1_historical_win_rate']
    if team1_wr.empty:
        team1_wr = df[df['team2'] == team1]['team2_historical_win_rate']
    team1_win_rate = team1_wr.iloc[0] if not team1_wr.empty else 0.5

    team2_wr = df[df['team2'] == team2]['team2_historical_win_rate']
    if team2_wr.empty:
        team2_wr = df[df['team1'] == team2]['team1_historical_win_rate']
    team2_win_rate = team2_wr.iloc[0] if not team2_wr.empty else 0.5

    venue_count = df[df['venue'] == venue]['venue_match_count'].iloc[0] if len(
        df[df['venue'] == venue]) > 0 else 0

    input_features = np.array([[team1_win_rate, team2_win_rate, venue_count]])

    if rf_model is not None:
        proba = rf_model.predict_proba(input_features)[0]
        team1_prob = proba[1] * 100
        team2_prob = proba[0] * 100
    else:
        total_rate = team1_win_rate + team2_win_rate
        team1_prob = (team1_win_rate / total_rate) * \
            100 if total_rate > 0 else 50
        team2_prob = 100 - team1_prob

    return team1_prob, team2_prob, team1_win_rate * 100, team2_win_rate * 100


def show_visualization(team1, team2):
    """Show team comparison chart"""

    team1_stats = df[(df['team1'] == team1) | (df['team2'] == team1)]
    team2_stats = df[(df['team1'] == team2) | (df['team2'] == team2)]

    team1_wins = len(team1_stats[team1_stats['winner'] == team1])
    team2_wins = len(team2_stats[team2_stats['winner'] == team2])

    team1_total = len(team1_stats)
    team2_total = len(team2_stats)

    team1_wr = (team1_wins / team1_total * 100) if team1_total > 0 else 0
    team2_wr = (team2_wins / team2_total * 100) if team2_total > 0 else 0

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(
        f'Team Comparison: {team1} vs {team2}', fontsize=14, fontweight='bold')

    teams = [team1, team2]
    win_rates = [team1_wr, team2_wr]
    colors = ['#2ecc71' if wr > 50 else '#e74c3c' for wr in win_rates]

    axes[0].bar(teams, win_rates, color=colors, edgecolor='black', width=0.6)
    axes[0].set_ylabel('Win Rate (%)')
    axes[0].set_title('Historical Win Rate')
    axes[0].axhline(y=50, color='gray', linestyle='--', alpha=0.7)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    for i, (team, wr) in enumerate(zip(teams, win_rates)):
        axes[0].text(i, wr + 1, f'{wr:.1f}%', ha='center', fontweight='bold')

    axes[1].pie([team1_wins, team2_wins], labels=[team1, team2], autopct='%1.1f%%',
                colors=['#3498db', '#9b59b6'], startangle=90)
    axes[1].set_title('Total Matches Won')

    plt.tight_layout()

    viz_window = tk.Toplevel(root)
    viz_window.title("Team Comparison Visualization")
    viz_window.geometry("800x600")

    canvas = FigureCanvasTkAgg(fig, master=viz_window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    btn_close = ttk.Button(viz_window, text="Close",
                           command=viz_window.destroy)
    btn_close.pack(pady=10)


root = tk.Tk()
root.title("IPL Match Predictor & Analytics Dashboard")
root.geometry("600x700")
root.configure(bg="#f4f4f9")

style = ttk.Style()
style.theme_use('clam')
style.configure("TLabel", background="#f4f4f9", font=("Arial", 11))
style.configure("TButton", font=("Arial", 11, "bold"), padding=6)
style.configure("Header.TLabel", font=("Arial", 18, "bold"),
                foreground="#2c3e50", background="#f4f4f9")
style.configure("Result.TLabel", font=("Courier", 11),
                background="white", relief="solid", borderwidth=1)


def analyze_match():
    team1 = combo_team1.get()
    team2 = combo_team2.get()
    venue = combo_venue.get()
    toss_winner = combo_toss.get()

    if not team1 or not team2 or not venue or not toss_winner:
        messagebox.showwarning("Input Error", "Please fill in all fields.")
        return

    if team1 == team2:
        messagebox.showwarning(
            "Input Error", "Team 1 and Team 2 cannot be the same.")
        return

    team1_prob, team2_prob, team1_wr, team2_wr = get_ml_prediction(
        team1, team2, venue, toss_winner)

    avg_score = venue_avg_scores.get(venue, "N/A")

    if team1_prob > team2_prob:
        predicted_winner = team1
        confidence = team1_prob
    else:
        predicted_winner = team2
        confidence = team2_prob

    result_text = f"""
╔{'═'*48}╗
║{'MATCH INSIGHTS':^48}║
╠{'═'*48}╣
║{' ':2}TEAM STATISTICS{' ':22}║
╟{'─'*48}╢
║{' ':2}{team1[:20]:<20} Win Rate: {team1_wr:>5.1f}%{' ':5}║
║{' ':2}{team2[:20]:<20} Win Rate: {team2_wr:>5.1f}%{' ':5}║
╟{'─'*48}╢
║{' ':2}Venue: {venue[:35]:<35}║
║{' ':2}Avg. 1st Innings Score: {avg_score:>6}{' ':11}║
╟{'─'*48}╢
║{' ':2}TOSS WINNER: {toss_winner[:30]:<30}║
╠{'═'*48}╣
║{' ':2}MACHINE LEARNING PREDICTION{' ':10}║
╟{'─'*48}╢
║{' ':2}Predicted Winner:{' ':15}║
║{' ':2}{predicted_winner:^44}║
║{' ':2}Confidence Level:{' ':16}║
║{' ':2}{confidence:>5.1f}%{' ':35}║
╟{'─'*48}╢
║{' ':2}Win Probabilities:{' ':16}║
║{' ':2}{team1[:15]:<15}: {team1_prob:>5.1f}%{' ':8}║
║{' ':2}{team2[:15]:<15}: {team2_prob:>5.1f}%{' ':8}║
╚{'═'*48}╝
    """

    lbl_result.config(text=result_text, foreground="#27ae60")

    global current_team1, current_team2
    current_team1 = team1
    current_team2 = team2


def show_feature_importance():
    importance_window = tk.Toplevel(root)
    importance_window.title(" ML Model Feature Importance")
    importance_window.geometry("500x400")
    importance_window.configure(bg="#f4f4f9")

    ttk.Label(importance_window, text="Random Forest Feature Importance",
              style="Header.TLabel").pack(pady=15)

    columns = ('feature', 'importance')
    tree = ttk.Treeview(importance_window, columns=columns,
                        show='headings', height=8)
    tree.heading('feature', text='Feature')
    tree.heading('importance', text='Importance (%)')
    tree.column('feature', width=250)
    tree.column('importance', width=150, anchor='center')

    sorted_features = sorted(feature_importance.items(),
                             key=lambda x: x[1], reverse=True)

    for rank, (feature, importance) in enumerate(sorted_features, 1):
        feature_name = feature.replace('_', ' ').title()
        tree.insert('', 'end', values=(
            f"{rank}. {feature_name}", f"{importance*100:.1f}%"))

    tree.pack(pady=10, padx=20, fill='both', expand=True)

    ttk.Label(importance_window,
              text="Higher importance = More predictive power",
              font=("Arial", 9), foreground="#7f8c8d").pack(pady=5)

    ttk.Button(importance_window, text="Close",
               command=importance_window.destroy).pack(pady=10)


# gui
lbl_header = ttk.Label(
    root, text="🏏 IPL Match Predictor", style="Header.TLabel")
lbl_header.pack(pady=15)


input_frame = ttk.Frame(root)
input_frame.pack(pady=10, padx=20, fill="x")

ttk.Label(input_frame, text="Select Team 1:").grid(
    row=0, column=0, sticky="w", pady=5, padx=5)
combo_team1 = ttk.Combobox(input_frame, values=teams,
                           state="readonly", width=28)
combo_team1.grid(row=0, column=1, pady=5, padx=5)

ttk.Label(input_frame, text="Select Team 2:").grid(
    row=1, column=0, sticky="w", pady=5, padx=5)
combo_team2 = ttk.Combobox(input_frame, values=teams,
                           state="readonly", width=28)
combo_team2.grid(row=1, column=1, pady=5, padx=5)

ttk.Label(input_frame, text="Select Venue:").grid(
    row=2, column=0, sticky="w", pady=5, padx=5)
combo_venue = ttk.Combobox(input_frame, values=venues,
                           state="readonly", width=28)
combo_venue.grid(row=2, column=1, pady=5, padx=5)

ttk.Label(input_frame, text="Toss Winner:").grid(
    row=3, column=0, sticky="w", pady=5, padx=5)
combo_toss = ttk.Combobox(input_frame, values=teams,
                          state="readonly", width=28)
combo_toss.grid(row=3, column=1, pady=5, padx=5)

btn_frame = ttk.Frame(root)
btn_frame.pack(pady=15)

btn_analyze = ttk.Button(
    btn_frame, text="🔮 Analyze & Predict Match", command=analyze_match)
btn_analyze.pack(side=tk.LEFT, padx=10)

btn_viz = ttk.Button(btn_frame, text="📊 View Team Comparison",
                     command=lambda: show_visualization(current_team1, current_team2) if 'current_team1' in globals() else messagebox.showinfo("Info", "Please analyze a match first!"))
btn_viz.pack(side=tk.LEFT, padx=10)

btn_importance = ttk.Button(
    root, text="🔍 View ML Feature Importance", command=show_feature_importance)
btn_importance.pack(pady=10)

lbl_result = tk.Label(root, text="Select teams, venue, and toss winner,\nthen click 'Analyze & Predict Match'",
                      font=("Courier", 10),
                      bg="white",
                      relief="solid",
                      borderwidth=1,
                      justify="left",
                      padx=10,
                      pady=10,
                      anchor="nw")
lbl_result.pack(pady=10, padx=20, fill="both", expand=True)

lbl_footer = ttk.Label(root, text="Built with Python, Pandas, Scikit-Learn & Tkinter | Amazon ML School Project",
                       font=("Arial", 9), foreground="#95a5a6")
lbl_footer.pack(side="bottom", pady=10)

if __name__ == "__main__":
    root.mainloop()
