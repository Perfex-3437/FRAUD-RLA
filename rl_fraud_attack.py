import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from stable_baselines3 import PPO
from sklearn.preprocessing import MinMaxScaler
import os
from pathlib import Path

# ==========================================
# CONFIGURATION & FILE PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
SCALER_PATH = MODEL_DIR / "fraud_scaler.joblib"
DEFENDER_MODEL_PATH = MODEL_DIR / "xgboost_fraud_model.json"
PPO_MODEL_PATH = MODEL_DIR / "ppo_fraud_attack_agent"
# Models are trained once when their artifacts are absent, then loaded on later runs.
# Set this to True only when an intentional retraining run is needed.
FORCE_RETRAIN = False

# ==========================================
# 1. LOAD AND PREPARE REAL NIBSS DATA
# ==========================================
print("Loading NIBSS Dataset...")
file_path = BASE_DIR / "data" / "nibss_fraud_fixed.csv"

if not os.path.exists(file_path):
    print(f"🚨 ERROR: Could not find {file_path}. Did you run the fix_dataset.py script?")
    exit()

df = pd.read_csv(file_path)
df = df.fillna(0)

obs_cols = ['hour', 'merchant_risk_score', 'tx_count_24h', 'velocity_score']
action_col = 'amount'
target_col = 'is_fraud'

# X = Features (Time, Risk, Velocity, Amount)
# y = Target (0 for safe, 1 for fraud)
X = df[obs_cols + [action_col]].copy()
y = df[target_col].astype(int).copy()

# Split data (stratify=y ensures we get fraud cases in both train and test)
X_train, X_test, y_train, y_test = train_test_split(
    X.values, y.values, test_size=0.2, random_state=42, stratify=y
)

# Scale everything between 0 and 1 (Neural Networks require this to learn)
if not FORCE_RETRAIN and SCALER_PATH.exists():
    scaler = joblib.load(SCALER_PATH)
    print("✅ Loaded saved feature scaler.")
else:
    scaler = MinMaxScaler().fit(X_train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print("✅ Feature scaler trained and saved.")

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 2. TRAIN THE DEFENDER (XGBoost)
# ==========================================
if not FORCE_RETRAIN and DEFENDER_MODEL_PATH.exists():
    defender_model = xgb.XGBClassifier()
    defender_model.load_model(DEFENDER_MODEL_PATH)
    print(f"\n✅ Loaded saved XGBoost model.")
else:
    print("\nTraining XGBoost Fraud Model...")
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    defender_model = xgb.XGBClassifier(scale_pos_weight=ratio, eval_metric='logloss')
    defender_model.fit(X_train_scaled, y_train)
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    defender_model.save_model(DEFENDER_MODEL_PATH)
    print(f"✅ XGBoost Model Trained.")

# ==========================================
# 3. THE RL ENVIRONMENT (The Attacker)
# ==========================================
# ==========================================
# 3. THE RL ENVIRONMENT (The Attacker)
# ==========================================
class NibssFraudAttackEnv(gym.Env):
    def __init__(self, classifier, test_data):
        super(NibssFraudAttackEnv, self).__init__()
        self.classifier = classifier
        self.test_data = test_data
        
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        
        # ACTION SPACE: Multiplier from 0.85 to 1.15 (-15% to +15%)
        # This forces realistic changes regardless of the dataset's max value.
        self.action_space = spaces.Box(low=0.85, high=1.15, shape=(1,), dtype=np.float32)
        
        self.current_obs = None
        self.current_original_amount = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = np.random.randint(0, len(self.test_data))
        self.current_obs = self.test_data[idx][:4].astype(np.float32)
        self.current_original_amount = self.test_data[idx][4]
        return self.current_obs, {}

    def step(self, action):
        # action[0] is a multiplier (e.g., 0.95 means 5% smaller, 1.05 means 5% larger)
        multiplier = action[0]
        
        # Apply the multiplier, ensuring it stays between 0 and 1
        mutated_amount = np.clip(self.current_original_amount * multiplier, 0.0, 1.0)
        
        transaction = np.concatenate([self.current_obs, [mutated_amount]]).reshape(1, -1)
        prediction = self.classifier.predict(transaction)[0]
        
        if prediction == 0: # BYPASS SUCCESSFUL
            # Reward = 10.0, minus a penalty for how much the amount was changed
            change_penalty = abs(multiplier - 1.0) * 50.0
            reward = 10.0 - change_penalty
            terminated = True 
        else: 
            reward = -10.0 
            terminated = False 
        
        return self.current_obs, reward, terminated, False, {}
# ==========================================
# 4. TRAIN THE RL AGENT (PPO)
# ==========================================
env = NibssFraudAttackEnv(defender_model, X_test_scaled)

if not FORCE_RETRAIN and PPO_MODEL_PATH.with_suffix(".zip").exists():
    agent = PPO.load(PPO_MODEL_PATH, env=env)
else:
    print("\n🤖 Training PPO Agent (Learning the decision boundary)...")
    policy_kwargs = dict(net_arch=dict(pi=[32, 32], vf=[32, 32]))
    agent = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=0, learning_rate=0.001)
    # Increase steps to 50k so it learns the tight boundary
    agent.learn(total_timesteps=50000) 
    agent.save(PPO_MODEL_PATH)

# ==========================================
# 5. EXECUTE THE ATTACK (THE PROOF)
# ==========================================
print("\n--- 🚨 EXECUTING ADVERSARIAL ATTACK ON NIBSS DATA 🚨 ---")

y_pred_test = defender_model.predict(X_test_scaled)
caught_fraud_indices = np.where((y_test == 1) & (y_pred_test == 1))[0]

if len(caught_fraud_indices) == 0:
    print("❌ No caught frauds found.")
    exit()

target_idx = caught_fraud_indices[0]
original_tx = X_test_scaled[target_idx]
known_obs = original_tx[:4]
original_amount = original_tx[4]

# 1. Verify original is caught
orig_pred = defender_model.predict(original_tx.reshape(1, -1))[0]
print(f"Original Transaction (Scaled): {original_amount:.4f}")
print(f"XGBoost Prediction: {'FRAUD (Caught)' if orig_pred == 1 else 'SAFE'}")

# 2. Let RL Agent mutate the amount
action, _states = agent.predict(known_obs, deterministic=True)
multiplier = action[0]
mutated_amount = np.clip(original_amount * multiplier, 0.0, 1.0)
mutated_tx = np.concatenate([known_obs, [mutated_amount]]).reshape(1, -1)

# 3. Test mutated transaction
mut_pred = defender_model.predict(mutated_tx)[0]
print(f"\nMutated Transaction (Scaled): {mutated_amount:.4f}")
print(f"XGBoost Prediction: {'FRAUD (Caught)' if mut_pred == 1 else 'SAFE (BYPASSED!)'}")

# 4. Reverse Scaling for Real Currency
real_original = scaler.inverse_transform(original_tx.reshape(1, -1))[0][4]
real_mutated = scaler.inverse_transform(mutated_tx)[0][4]

print("\n--- 💰 REAL-WORLD IMPACT ---")
print(f"Original Fraud Amount: ₦{real_original:,.2f}")
print(f"Mutated Fraud Amount: ₦{real_mutated:,.2f}")
# We calculate the percent change in real-world terms
percent_change = ((real_mutated - real_original) / real_original) * 100
print(f"Percent Change: {percent_change:+.2f}%")
