import streamlit as st
import pickle
import pandas as pd
import numpy as np
import sklearn

# Load the model with compatibility fix
try:
    pipe = pickle.load(open('pipe (5).pkl', 'rb'))
except AttributeError:
    st.warning("Fixing scikit-learn compatibility...")
    class _RemainderColsList(list): pass
    import sklearn.compose._column_transformer as ct
    ct._RemainderColsList = _RemainderColsList
    pipe = pickle.load(open('pipe (5).pkl', 'rb'))

# Constants
MAX_BALLS_PER_OVER = 6
MAX_RUNS_PER_BALL = 7
MAX_RUNS_PER_OVER = MAX_BALLS_PER_OVER * MAX_RUNS_PER_BALL
MAX_POSSIBLE_RUNS = 20 * MAX_RUNS_PER_OVER  
REALISTIC_MAX_RUNS = 300
MAX_WICKETS = 10
MAX_OVERS = 20
MAX_SCORE_EXCEED = 5  

teams = sorted([
    'Chennai Super Kings', 'Delhi Capitals', 
    'Kolkata Knight Riders', 'Mumbai Indians',
    'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bangalore',
    'Sunrisers Hyderabad'
])

cities = sorted([
    'Ahmedabad', 'Bangalore', 'Chandigarh', 'Chennai', 'Delhi',
    'Dharamsala', 'Guwahati', 'Hyderabad', 'Jaipur', 'Kolkata',
    'Lucknow', 'Mohali', 'Mumbai', 'Pune', 'Visakhapatnam',
    'Abu Dhabi', 'Dubai', 'Sharjah', 'Johannesburg', 'Centurion',
    'Durban', 'Cape Town'
])

st.title("🏏 IPL Win Predictor")
 
def validate_inputs(target, score, overs, wickets):
    errors = []
    
    # Convert and validate overs
    try:
        overs = float(overs)
        if overs <= 0:
            errors.append("🚫 At least 0.1 overs must be bowled to predict")
        elif overs > MAX_OVERS:
            errors.append(f"🚫 Overs cannot exceed {MAX_OVERS}")
    except:
        errors.append("🚫 Invalid overs value")
        return errors
    
    # Validate wickets
    if wickets > MAX_WICKETS:
        errors.append(f"🚫 Wickets cannot exceed {MAX_WICKETS}")
    
    # Validate target and score
    if target > MAX_POSSIBLE_RUNS:
        errors.append(f"🚫 Target cannot exceed {MAX_POSSIBLE_RUNS}")
    elif target > REALISTIC_MAX_RUNS:
        st.warning(f"⚠️ Note: Target exceeds realistic maximum of {REALISTIC_MAX_RUNS}")
    
    if score > MAX_POSSIBLE_RUNS:
        errors.append(f"🚫 Score cannot exceed {MAX_POSSIBLE_RUNS}")
    elif score > REALISTIC_MAX_RUNS:
        st.warning(f"⚠️ Note: Score exceeds realistic maximum of {REALISTIC_MAX_RUNS}")
    
    # Allow score to exceed target by up to 5 runs
    if target > 0 and score > target + MAX_SCORE_EXCEED:
        errors.append(f"🚫 Score cannot exceed target by more than {MAX_SCORE_EXCEED} runs")
    
    # Impossible scenario: target chased with all wickets fallen
    if score >= target and wickets >= MAX_WICKETS:
        errors.append("🚫 Impossible: Cannot chase target with all wickets fallen")
    
    return errors if errors else None

# Main UI layout
st.header("Match Details")

# Team selection in columns
col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("Batting Team", teams)
with col2:
    bowling_team = st.selectbox("Bowling Team", [t for t in teams if t != batting_team])

selected_city = st.selectbox("Host City", cities)

# Match parameters
st.header("Match Parameters")
target = st.number_input("Target Runs", min_value=1, value=150, step=1)

st.header("Current Match Status")
col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input("Current Score", min_value=0, value=0, step=1)
with col4:
    overs = st.number_input("Overs Completed", min_value=0.0, value=0.1, step=0.1, format="%.1f")
with col5:
    wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10, value=0, step=1)

# Prediction button
if st.button("Predict Probability", type="primary"):
    # Validate inputs
    errors = validate_inputs(target, score, overs, wickets)
    
    if errors:
        st.error("## 🚨 Invalid Inputs Detected")
        for error in errors:
            st.error(error)
        st.stop()
    
    # Additional check for zero overs
    if float(overs) <= 0:
        st.error("🚫 At least 0.1 overs must be bowled to predict")
        st.stop()
    
    # Match completion checks
    if score >= target:
        if wickets >= MAX_WICKETS:
            st.error("🚫 Impossible: Cannot chase target with all wickets fallen")
            st.stop()
        
        margin = score - target
        if margin <= MAX_SCORE_EXCEED:
            st.success(f"🏆 {batting_team} won by {MAX_WICKETS - wickets} wickets (by {margin} runs)!")
            st.balloons()
            st.stop()
    
    if overs >= 20 or wickets >= 10:
        runs_short = target - score
        if runs_short == 1:
            st.success("🤝 Match Tied!")
        else:
            st.success(f"🏆 {bowling_team} won by {runs_short} runs!")
        st.stop()
    
    # Prediction for ongoing matches
    balls_left = 120 - int(overs * 6)
    crr = score / overs if overs > 0 else 0
    rrr = (target - score) * 6 / balls_left if balls_left > 0 else 0
    
    input_df = pd.DataFrame({
        "batting_team": [batting_team],
        "bowling_team": [bowling_team],
        "city": [selected_city],
        "runs_left": [target - score],
        "balls_left": [balls_left],
        "wickets": [wickets],
        "total_runs_x": [target],
        "crr": [crr],
        "rrr": [rrr],
        "wickets_left": [10 - wickets],
        "wicket_pressure": [np.exp(-(10 - wickets))],
        "pressure_index": [rrr / crr if crr > 0 else 0],
        "combined_pressure": [0]
    })
    
    input_df['combined_pressure'] = input_df['pressure_index'] * input_df['wicket_pressure']
    
    try:
        win_prob = pipe.predict_proba(input_df)[0][1]
        batting_prob = round(win_prob * 100)
        bowling_prob = round((1 - win_prob) * 100)
        
        st.header("Match Prediction")
        
        # Determine which team is ahead
        if win_prob > 0.5:
            leading_team = batting_team
            trailing_team = bowling_team
        else:
            leading_team = bowling_team
            trailing_team = batting_team
        
        # Display probabilities with arrows
        col6, col7 = st.columns(2)
        with col6:
            if win_prob > 0.5:
                st.metric(label=batting_team, 
                         value=f"{batting_prob}% win chance",
                         delta="↑ Leading",
                         delta_color="normal")
            else:
                st.metric(label=batting_team, 
                         value=f"{batting_prob}% win chance",
                         delta="↓ Trailing",
                         delta_color="inverse")
        
        with col7:
            if win_prob < 0.5:
                st.metric(label=bowling_team, 
                         value=f"{bowling_prob}% win chance",
                         delta="↑ Leading",
                         delta_color="normal")
            else:
                st.metric(label=bowling_team, 
                         value=f"{bowling_prob}% win chance",
                         delta="↓ Trailing",
                         delta_color="inverse")
        
        # Add visual indicator
        if win_prob > 0.7:
            st.success(f"🏆 {batting_team} is strongly favored to win!")
        elif win_prob > 0.5:
            st.info(f"⚖️ {batting_team} has a slight edge!")
        else:
            st.error(f"🛡️ {bowling_team} is currently on top!")
            
    except Exception as e:
        st.error("🚨 An error occurred during prediction.")
        st.exception(e)