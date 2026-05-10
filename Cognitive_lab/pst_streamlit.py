"""
Probabilistic Selection Task (PST) — Streamlit implementation
Based on Frank, Seeberger, & O'Reilly (2004), "By Carrot or By Stick", Science.

A reward-learning paradigm used in Parkinson's disease research to dissociate
positive (Go / direct pathway) from negative (NoGo / indirect pathway) learning.

Run locally:
    pip install streamlit pandas plotly
    streamlit run pst_streamlit.py
"""

import random

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# Configuration
# ============================================================
st.set_page_config(
    page_title="Probabilistic Selection Task",
    layout="wide",
    page_icon="🧠",
)

# Abstract symbols (Hiragana — chosen because they're hard to verbalize,
# as in Frank et al.'s original paradigm)
SYMBOLS = {
    "A": "あ", "B": "い",
    "C": "う", "D": "え",
    "E": "お", "F": "か",
}

REWARD_PROBS = {
    "A": 0.80, "B": 0.20,   # 80/20 pair
    "C": 0.70, "D": 0.30,   # 70/30 pair
    "E": 0.60, "F": 0.40,   # 60/40 pair
}

TRAINING_PAIRS = [("A", "B"), ("C", "D"), ("E", "F")]
TRIALS_PER_TRAINING_PAIR = 20      # 60 training trials total
TEST_REPS_NOVEL = 4                # 8 novel pairs × 4 reps = 32 test trials
TEST_REPS_TRAINING_AS_CONTROL = 2  # 3 training pairs × 2 reps = 6
                                   # → 38 test trials total


# ============================================================
# Trial generation
# ============================================================
def generate_training_trials():
    trials = [pair for pair in TRAINING_PAIRS for _ in range(TRIALS_PER_TRAINING_PAIR)]
    random.shuffle(trials)
    # second element = whether to swap left/right display
    return [(p, random.random() < 0.5) for p in trials]


def generate_test_trials():
    pairs = []
    # Novel "Choose-A" pairs (positive learning probes)
    for partner in ["C", "D", "E", "F"]:
        for _ in range(TEST_REPS_NOVEL):
            pairs.append(("A", partner))
    # Novel "Avoid-B" pairs (negative learning probes)
    for partner in ["C", "D", "E", "F"]:
        for _ in range(TEST_REPS_NOVEL):
            pairs.append(("B", partner))
    # Training pairs as control
    for pair in TRAINING_PAIRS:
        for _ in range(TEST_REPS_TRAINING_AS_CONTROL):
            pairs.append(pair)
    random.shuffle(pairs)
    return [(p, random.random() < 0.5) for p in pairs]


# ============================================================
# Session state
# ============================================================
def reset_game():
    st.session_state.phase = "instructions"
    st.session_state.trial_idx = 0
    st.session_state.training_history = []
    st.session_state.test_history = []
    st.session_state.total_reward = 0
    st.session_state.training_trials = generate_training_trials()
    st.session_state.test_trials = generate_test_trials()
    st.session_state.last_reward = None
    st.session_state.show_feedback = False


if "phase" not in st.session_state:
    reset_game()


# ============================================================
# Game logic
# ============================================================
def get_reward(stim):
    return 1 if random.random() < REWARD_PROBS[stim] else 0


def record_training_choice(chosen, other):
    reward = get_reward(chosen)
    st.session_state.total_reward += reward
    pair_key = "".join(sorted([chosen, other]))
    st.session_state.training_history.append({
        "trial": len(st.session_state.training_history) + 1,
        "pair": pair_key,
        "chosen": chosen,
        "other": other,
        "reward": reward,
        "cum_reward": st.session_state.total_reward,
        "optimal": int(REWARD_PROBS[chosen] > REWARD_PROBS[other]),
    })
    st.session_state.last_reward = reward
    st.session_state.show_feedback = True


def record_test_choice(chosen, other):
    pair_key = "".join(sorted([chosen, other]))
    st.session_state.test_history.append({
        "trial": len(st.session_state.test_history) + 1,
        "pair": pair_key,
        "chosen": chosen,
        "other": other,
        "optimal": int(REWARD_PROBS[chosen] > REWARD_PROBS[other]),
    })
    st.session_state.trial_idx += 1


# ============================================================
# Reusable UI components
# ============================================================
STIM_CSS = """
<style>
.stim-display {
    font-size: 140px;
    text-align: center;
    padding: 30px 20px;
    margin: 10px 0;
    background: #f0f2f6;
    border-radius: 16px;
    line-height: 1.0;
}
</style>
"""


def render_choice_screen(left, right, on_choose):
    st.markdown(STIM_CSS, unsafe_allow_html=True)
    st.markdown("### Pick a symbol")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"<div class='stim-display'>{SYMBOLS[left]}</div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Choose left",
            key=f"L_{st.session_state.phase}_{st.session_state.trial_idx}",
            use_container_width=True,
            type="primary",
        ):
            on_choose(left, right)
            st.rerun()
    with c2:
        st.markdown(
            f"<div class='stim-display'>{SYMBOLS[right]}</div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Choose right",
            key=f"R_{st.session_state.phase}_{st.session_state.trial_idx}",
            use_container_width=True,
            type="primary",
        ):
            on_choose(right, left)
            st.rerun()


def render_live_reward_chart():
    if not st.session_state.training_history:
        st.info("Your reward chart will appear here as you play.")
        return
    df = pd.DataFrame(st.session_state.training_history)
    fig = px.line(df, x="trial", y="cum_reward", markers=True)
    fig.update_layout(
        title="Total reward — live",
        height=260,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Trial",
        yaxis_title="Cumulative reward",
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# Pages
# ============================================================
def page_instructions():
    st.title("🧠 Probabilistic Selection Task")
    st.markdown(
        """
A computer-based version of **Frank, Seeberger, & O'Reilly (2004)** —
a classic paradigm for studying reward-based learning, particularly the
dopamine system in Parkinson's disease research.

---

### How to play

On each trial you'll see **two symbols**. Pick the one you think is more likely
to give you a reward. Feedback is **probabilistic** — even the "good" symbols
sometimes lose, and the "bad" symbols sometimes win. You'll need to learn
through trial and error which symbols tend to be better.

### The two phases

**🟢 Training (60 trials)** — You'll see one of three symbol pairs each trial.
After each choice you get feedback: ✅ +1 reward or ❌ 0. Your running total
is shown live next to the play area.

**🟡 Test (38 trials)** — Symbols get mixed into **new combinations** you
haven't seen before. **No feedback** is given — just choose based on what you
learned during training.

### What this task measures

The test phase secretly probes two separable learning systems:

- **Choose-A accuracy** → how well you learned to *approach* the most
  rewarding symbol (positive prediction error / direct "Go" pathway)
- **Avoid-B accuracy** → how well you learned to *avoid* the least
  rewarding symbol (negative prediction error / indirect "NoGo" pathway)

In Frank's original work, PD patients **off** dopaminergic medication showed
enhanced *avoidance* learning, while patients **on** medication showed
enhanced *approach* learning — a clean double dissociation that mapped onto
basal-ganglia pathway models.

---
        """
    )

    if st.button("▶️ Start training", type="primary", use_container_width=True):
        st.session_state.phase = "training"
        st.rerun()


def page_training():
    n = len(st.session_state.training_trials)
    idx = st.session_state.trial_idx

    if idx >= n:
        st.session_state.phase = "transition"
        st.session_state.trial_idx = 0
        st.rerun()
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Phase", "🟢 Training")
    c2.metric("Trial", f"{idx + 1} / {n}")
    c3.metric("Total reward", st.session_state.total_reward)
    st.progress(idx / n)

    pair, swap = st.session_state.training_trials[idx]
    left, right = (pair[1], pair[0]) if swap else pair

    main, side = st.columns([2, 1])
    with main:
        if st.session_state.show_feedback:
            r = st.session_state.last_reward
            if r == 1:
                st.success("## ✅  +1 reward!")
            else:
                st.error("## ❌  No reward")
            if st.button("Continue →", type="primary", use_container_width=True):
                st.session_state.trial_idx += 1
                st.session_state.show_feedback = False
                st.rerun()
        else:
            render_choice_screen(left, right, record_training_choice)
    with side:
        render_live_reward_chart()


def page_transition():
    st.title("🟡 Training complete!")
    n_trials = len(st.session_state.training_history)
    train_df = pd.DataFrame(st.session_state.training_history)
    optimal_pct = train_df["optimal"].mean() * 100 if n_trials else 0

    st.markdown(
        f"""
You finished training with **{st.session_state.total_reward} points** out of
{n_trials} trials, and chose the higher-probability symbol on
**{optimal_pct:.0f}%** of trials.

---

### Test phase instructions

Now you'll see the same symbols but in **new combinations** you haven't seen before.

- **No feedback** is given on these trials.
- Pick whichever symbol you think is best based on what you learned in training.
- Trust your gut — even if you're not sure, go with your instinct.

---
        """
    )

    if st.button("▶️ Begin test phase", type="primary", use_container_width=True):
        st.session_state.phase = "test"
        st.session_state.trial_idx = 0
        st.rerun()


def page_test():
    n = len(st.session_state.test_trials)
    idx = st.session_state.trial_idx

    if idx >= n:
        st.session_state.phase = "results"
        st.rerun()
        return

    c1, c2 = st.columns(2)
    c1.metric("Phase", "🟡 Test (no feedback)")
    c2.metric("Trial", f"{idx + 1} / {n}")
    st.progress(idx / n)

    pair, swap = st.session_state.test_trials[idx]
    left, right = (pair[1], pair[0]) if swap else pair
    render_choice_screen(left, right, record_test_choice)


def page_results():
    st.title("🏁 Results")

    train_df = pd.DataFrame(st.session_state.training_history)
    test_df = pd.DataFrame(st.session_state.test_history)

    # ---------- Headline metrics ----------
    total_reward = st.session_state.total_reward
    train_optimal_rate = train_df["optimal"].mean() if len(train_df) else 0.0

    # Choose-A: trials containing A but not B (i.e., A vs C/D/E/F)
    choose_a = test_df[
        test_df["pair"].str.contains("A") & ~test_df["pair"].str.contains("B")
    ]
    choose_a_acc = (
        (choose_a["chosen"] == "A").mean() if len(choose_a) else float("nan")
    )

    # Avoid-B: trials containing B but not A (i.e., B vs C/D/E/F)
    # "Correct" means NOT picking B
    avoid_b = test_df[
        test_df["pair"].str.contains("B") & ~test_df["pair"].str.contains("A")
    ]
    avoid_b_acc = (
        (avoid_b["chosen"] != "B").mean() if len(avoid_b) else float("nan")
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total reward (training)", total_reward)
    m2.metric("Training accuracy", f"{train_optimal_rate * 100:.0f}%")
    m3.metric(
        "Choose-A accuracy",
        f"{choose_a_acc * 100:.0f}%" if not pd.isna(choose_a_acc) else "—",
        help="How often you picked A when A appeared with C/D/E/F. "
             "High = strong positive (Go) learning.",
    )
    m4.metric(
        "Avoid-B accuracy",
        f"{avoid_b_acc * 100:.0f}%" if not pd.isna(avoid_b_acc) else "—",
        help="How often you AVOIDED B when B appeared with C/D/E/F. "
             "High = strong negative (NoGo) learning.",
    )

    st.markdown("---")

    # ---------- Cumulative reward over training ----------
    st.subheader("📈 Training: cumulative reward")
    fig_cum = go.Figure()
    fig_cum.add_trace(
        go.Scatter(
            x=train_df["trial"],
            y=train_df["cum_reward"],
            mode="lines+markers",
            name="Your reward",
            line=dict(width=3),
        )
    )
    # Reference: chance accumulator (avg ~0.5/trial)
    fig_cum.add_trace(
        go.Scatter(
            x=train_df["trial"],
            y=train_df["trial"] * 0.5,
            mode="lines",
            name="Chance (50%)",
            line=dict(dash="dash", color="gray"),
        )
    )
    # Reference: optimal-policy accumulator (avg expected reward = 0.7)
    fig_cum.add_trace(
        go.Scatter(
            x=train_df["trial"],
            y=train_df["trial"] * 0.7,
            mode="lines",
            name="Optimal policy (~70%)",
            line=dict(dash="dot", color="green"),
        )
    )
    fig_cum.update_layout(
        height=360,
        xaxis_title="Trial",
        yaxis_title="Cumulative reward",
    )
    st.plotly_chart(fig_cum, use_container_width=True)

    # ---------- Per-pair learning curves ----------
    st.subheader("📚 Learning curves per pair")
    pair_label_map = {"AB": "AB (80/20)", "CD": "CD (70/30)", "EF": "EF (60/40)"}
    rolling_chunks = []
    for pair in ["AB", "CD", "EF"]:
        sub = (
            train_df[train_df["pair"] == pair]
            .copy()
            .reset_index(drop=True)
        )
        if len(sub) == 0:
            continue
        sub["rolling_acc"] = sub["optimal"].rolling(window=5, min_periods=1).mean()
        sub["within_pair_trial"] = range(1, len(sub) + 1)
        sub["pair_label"] = pair_label_map[pair]
        rolling_chunks.append(sub)
    rolling_df = pd.concat(rolling_chunks, ignore_index=True)
    fig_lc = px.line(
        rolling_df,
        x="within_pair_trial",
        y="rolling_acc",
        color="pair_label",
        markers=True,
    )
    fig_lc.update_layout(
        title="Rolling accuracy (5-trial window)",
        height=380,
        xaxis_title="Trial within pair",
        yaxis_title="P(optimal choice)",
        yaxis=dict(range=[0, 1]),
        legend_title="Pair",
    )
    fig_lc.add_hline(
        y=0.5, line_dash="dash", line_color="gray", annotation_text="Chance"
    )
    st.plotly_chart(fig_lc, use_container_width=True)

    # ---------- Test phase: positive vs negative learning ----------
    st.subheader("🎯 Test phase: positive vs negative learning")
    fig_ab = go.Figure()
    fig_ab.add_trace(
        go.Bar(
            x=["Choose-A (positive learning)", "Avoid-B (negative learning)"],
            y=[
                choose_a_acc * 100 if not pd.isna(choose_a_acc) else 0,
                avoid_b_acc * 100 if not pd.isna(avoid_b_acc) else 0,
            ],
            marker_color=["#2ecc71", "#e74c3c"],
            text=[
                f"{choose_a_acc * 100:.0f}%" if not pd.isna(choose_a_acc) else "—",
                f"{avoid_b_acc * 100:.0f}%" if not pd.isna(avoid_b_acc) else "—",
            ],
            textposition="outside",
        )
    )
    fig_ab.add_hline(
        y=50, line_dash="dash", line_color="gray", annotation_text="Chance (50%)"
    )
    fig_ab.update_layout(
        height=420,
        yaxis_title="Accuracy (%)",
        yaxis=dict(range=[0, 110]),
        showlegend=False,
    )
    st.plotly_chart(fig_ab, use_container_width=True)

    # ---------- Per-pair test breakdown ----------
    st.subheader("🔍 Test choices by pair")
    summary_rows = []
    for pair_str in sorted(test_df["pair"].unique()):
        sub = test_df[test_df["pair"] == pair_str]
        s1, s2 = pair_str[0], pair_str[1]
        better = s1 if REWARD_PROBS[s1] > REWARD_PROBS[s2] else s2
        worse = s2 if better == s1 else s1
        opt_rate = (sub["chosen"] == better).mean()
        summary_rows.append({
            "Pair": pair_str,
            "Better symbol": better,
            "P(reward) better / worse":
                f"{REWARD_PROBS[better]:.2f} / {REWARD_PROBS[worse]:.2f}",
            "N trials": len(sub),
            "P(optimal)": f"{opt_rate * 100:.0f}%",
        })
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ---------- Interpretation ----------
    st.markdown("---")
    st.subheader("🧬 Interpretation")
    if pd.isna(choose_a_acc) or pd.isna(avoid_b_acc):
        st.info("Not enough test trials to interpret.")
    else:
        diff = choose_a_acc - avoid_b_acc
        if abs(diff) < 0.10:
            verdict = (
                "**balanced profile** — your positive and negative learning "
                "systems performed similarly. This is typical of healthy "
                "controls in Frank's original studies."
            )
        elif diff > 0:
            verdict = (
                f"**positive-learning bias** (Choose-A exceeded Avoid-B by "
                f"{diff * 100:.0f} percentage points). In Frank's framework, "
                "this profile resembles **PD patients ON dopaminergic medication** — "
                "elevated tonic dopamine boosts the direct ('Go') pathway and "
                "amplifies positive prediction errors, while blunting the "
                "phasic dips needed to learn from negative outcomes."
            )
        else:
            verdict = (
                f"**negative-learning bias** (Avoid-B exceeded Choose-A by "
                f"{-diff * 100:.0f} percentage points). In Frank's framework, "
                "this profile resembles **PD patients OFF medication** — "
                "depleted tonic dopamine sensitizes the indirect ('NoGo') pathway, "
                "making negative outcomes more salient than rewards."
            )
        st.markdown(f"Your data show a {verdict}")
        st.caption(
            "⚠️ This is a single-session demo, not a clinical assessment. "
            "Real research replicates across many trials and participants."
        )

    # ---------- Data download ----------
    st.markdown("---")
    st.subheader("💾 Download your data")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download training data (CSV)",
            data=train_df.to_csv(index=False),
            file_name="pst_training.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download test data (CSV)",
            data=test_df.to_csv(index=False),
            file_name="pst_test.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    if st.button("🔄 Play again", type="primary", use_container_width=True):
        reset_game()
        st.rerun()


# ============================================================
# Router
# ============================================================
PAGES = {
    "instructions": page_instructions,
    "training": page_training,
    "transition": page_transition,
    "test": page_test,
    "results": page_results,
}
PAGES[st.session_state.phase]()