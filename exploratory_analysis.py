#!/usr/bin/env python3
"""
================================================================================
SUPPLEMENTARY FILE: ALPHA SIGNAL EXPLORATION
================================================================================
Author: Jeremy Zieba
Date: February 2026

PURPOSE:
--------
This file is supplementary material demonstrating how we researched and 
discovered alpha signals in options market microstructure. It is not the 
production system, but rather an illustration of our exploratory methodology.

Many additional signals and methodologies were tested but are omitted here 
for brevity. The specific alpha generation techniques are beyond the scope 
of this supplementary file - refer to the main paper for methodology details.

To replicate: plug in your own data files and adjust directory paths.

================================================================================
SIGN CONVENTION METHODOLOGY - DEALER POSITIONING MODEL
================================================================================

This model tracks dealer inventory from the DEALER'S PERSPECTIVE using algorithmic
trade classification. The sign conventions differ from typical market commentary
which often speaks loosely about "dealer gamma" without specifying direction.

Classification output:
    - side = +1: Dealer BOUGHT (customer sold to dealer)
    - side = -1: Dealer SOLD (customer bought from dealer)
    
The signed volume is then: signed_vol = trade_size × side

VANNA EXPOSURE (VEX) SIGN DYNAMICS:
-----------------------------------
VEX = Σ (signed_vol × vanna × 100 × spot × 0.01)

Because we assign dealer positioning directly, the sign arithmetic works as follows:

┌─────────────────────-┬────────┬─────────────┬─────────────┬───────────────────┐
│ Scenario             │ side   │ signed_vol  │ Nat. Vanna  │ VEX Contribution  │
├─────────────────────-┼────────┼─────────────┼─────────────┼───────────────────┤
│ Dealer buys OTM put  │   +1   │   +size     │  Negative   │     NEGATIVE      │
│ Dealer sells OTM put │   -1   │   -size     │  Negative   │     POSITIVE      │
│ Dealer buys OTM call │   +1   │   +size     │  Positive   │     POSITIVE      │
│ Dealer sells OTM call│   -1   │   -size     │  Positive   │     NEGATIVE      │
└─────────────────────-┴────────┴─────────────┴─────────────┴───────────────────┘

HEDGING IMPLICATIONS:
--------------------
NEGATIVE VEX (dealers long puts OR short calls):
    → When IV rises, dealer delta exposure becomes MORE NEGATIVE
    → Hedging response: DEALERS MUST BUY underlying

POSITIVE VEX (dealers short puts OR long calls):
    → When IV rises, dealer delta exposure becomes MORE POSITIVE  
    → Hedging response: DEALERS MUST SELL underlying

Note: Because we signed our inventory directly (positive = dealer long, negative = 
dealer short), our sign convention is reversed from how most vanna models describe 
dealer hedging. However, if one examines the table and traces how implied volatility 
affects delta on each type of options contract, the hedging directions are correct.

================================================================================
MATHEMATICAL PROOF: VANNA AND DELTA HEDGING PRESSURE
================================================================================

PROOF: IV increase causes delta change requiring hedge adjustment

Given:
    - Vanna ≡ ∂Δ/∂σ (sensitivity of delta to implied volatility)
    - For OTM calls: Vanna > 0 (higher IV → higher delta)
    - For OTM puts: Vanna < 0 (higher IV → more negative delta)

Numerical Example - Dealer Long 1000 OTM Puts:
----------------------------------------------
    Initial state:
        Put delta = -0.30
        Put vanna = -0.05 (per 1% IV change)
        Position delta = 1000 × 100 × (-0.30) = -30,000 delta
        
    After IV increases 5%:
        New delta = -0.30 + (-0.05 × 5) = -0.55
        New position delta = 1000 × 100 × (-0.55) = -55,000 delta
        
    Delta change = -55,000 - (-30,000) = -25,000
    
    To maintain delta neutrality:
        Dealer must BUY 25,000 shares of underlying
        
    VEX calculation:
        signed_vol = +1000 (dealer long)
        vanna = -0.05
        VEX contribution = +1000 × (-0.05) × ... = NEGATIVE
        
    ∴ Negative VEX correctly predicts buying pressure when IV rises. ∎

Numerical Example - Dealer Short 1000 OTM Puts:
-----------------------------------------------
    Initial state:
        Position delta = -1000 × 100 × (-0.30) = +30,000 delta
        (Short a negative delta = positive exposure)
        
    After IV increases 5%:
        Put delta becomes -0.55
        New position delta = -1000 × 100 × (-0.55) = +55,000 delta
        
    Delta change = +55,000 - (+30,000) = +25,000
    
    To maintain delta neutrality:
        Dealer must SELL 25,000 shares of underlying
        
    VEX calculation:
        signed_vol = -1000 (dealer short)
        vanna = -0.05
        VEX contribution = -1000 × (-0.05) × ... = POSITIVE
        
    ∴ Positive VEX correctly predicts selling pressure when IV rises. ∎

================================================================================
ADDITIONAL FACTORS TESTED (NOT INCLUDED IN THIS ANALYSIS)
================================================================================

The following factors were explored during our research but are excluded from
this document to protect alpha integrity. Preliminary testing indicates these
factors can substantially improve risk-adjusted returns when combined with the
signals presented herein.

1. CHARM (Delta Decay) Effects
2. Volume Overlay Signals
3. Market Cap Stratification
4. Regime Flip Detection
5. Forward Range Estimation
6. Cross-Asset Greek Aggregation (have not added to the algorithm yet)

All parameters have been custom-modeled for each individual ticker in the universe.

================================================================================
"""

import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime, timedelta
from scipy import stats
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION - UPDATE THESE PATHS FOR YOUR DATA
# =============================================================================

TICKER = "SPY"
BASE_DIR = "/home/jeremy/Documents/basic_fx/options"
CHAIN_DIR = os.path.join(BASE_DIR, "options_chain_tape", TICKER)
LEDGER_DIR = os.path.join(BASE_DIR, "options_tickers_CUMULATIVE_INVENTORY", TICKER)
SIGNAL_FILE = os.path.join(BASE_DIR, "MASTER_SIGNALS_IVRANK_VRP_CORRECT.csv")

TRADING_DAYS_PER_YEAR = 252
FORWARD_WINDOWS = [1, 5, 10, 21]
ZSCORE_LOOKBACK = 252


# =============================================================================
# DATA LOADING UTILITIES
# =============================================================================

def load_chain_files(max_files=None):
    """Load options chain files for the target ticker."""
    if not os.path.exists(CHAIN_DIR):
        raise FileNotFoundError(f"Chain directory not found: {CHAIN_DIR}")
    
    files = sorted([f for f in os.listdir(CHAIN_DIR) if f.endswith('.parquet')])
    
    date_to_file = {}
    for f in files:
        date_str = f.split('_')[0]
        if len(date_str) == 8 and date_str.isdigit():
            if date_str not in date_to_file:
                date_to_file[date_str] = f
            elif '_LIVE_' in f:
                date_to_file[date_str] = f
    
    if max_files:
        dates = sorted(date_to_file.keys())[-max_files:]
        date_to_file = {d: date_to_file[d] for d in dates}
    
    return date_to_file


def normalize_chain_df(df):
    """Standardize column names and data types."""
    df.columns = [c.lower().strip() for c in df.columns]
    
    if 'implied_vol' in df.columns and 'iv' not in df.columns:
        df['iv'] = df['implied_vol']
    
    if 'expiration' in df.columns:
        if df['expiration'].dtype in ['int64', 'int32']:
            df['exp_dt'] = pd.to_datetime(df['expiration'].astype(str), format='%Y%m%d', errors='coerce')
        else:
            df['exp_dt'] = pd.to_datetime(df['expiration'], errors='coerce')
    
    if 'right' in df.columns:
        df['option_type'] = df['right'].astype(str).str.upper().str[0]
    elif 'option_type' in df.columns:
        df['option_type'] = df['option_type'].astype(str).str.upper().str[0]
    
    return df


def extract_spot_price(df):
    """Extract underlying spot price from chain data."""
    for col in ['underlying_price', 'spot', 'stock_price']:
        if col in df.columns:
            val = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else None
            if val and val > 0:
                return float(val)
    return None


def load_dealer_positioning(date_str):
    """Load dealer positioning ledger for a given date."""
    ledger_path = os.path.join(LEDGER_DIR, f"ledger_delta_{date_str}.parquet")
    if not os.path.exists(ledger_path):
        return None
    try:
        return pd.read_parquet(ledger_path)
    except Exception:
        return None


# =============================================================================
# SECTION 1: EXPECTED MOVE TERM STRUCTURE
# =============================================================================

def calculate_atm_iv(df, snapshot_date, spot, dte_range):
    """Calculate ATM implied volatility for a given DTE range."""
    if 'exp_dt' not in df.columns or 'iv' not in df.columns:
        return None
    
    df = df.copy()
    df['dte'] = (df['exp_dt'] - snapshot_date).dt.days
    
    mask = (
        (df['dte'] >= dte_range[0]) & 
        (df['dte'] <= dte_range[1]) & 
        (df['iv'] > 0.01) & 
        (df['iv'] < 2.0)
    )
    filtered = df[mask]
    
    if filtered.empty:
        return None
    
    filtered['strike_dist'] = abs(filtered['strike'].astype(float) - spot)
    return filtered.nsmallest(4, 'strike_dist')['iv'].mean()


def analyze_expected_move_term_structure():
    """Compare near-term vs medium-term expected move predictions."""
    print("\n" + "="*80)
    print("EXPECTED MOVE TERM STRUCTURE ANALYSIS")
    print("="*80)
    
    date_files = load_chain_files()
    dates = sorted(date_files.keys())
    records = []
    
    for date_str in tqdm(dates, desc="Processing"):
        try:
            filepath = os.path.join(CHAIN_DIR, date_files[date_str])
            df = pd.read_parquet(filepath)
            df = normalize_chain_df(df)
            
            snapshot_date = pd.to_datetime(date_str, format='%Y%m%d')
            spot = extract_spot_price(df)
            
            if spot is None:
                continue
            
            iv_near = calculate_atm_iv(df, snapshot_date, spot, (3, 10))
            iv_medium = calculate_atm_iv(df, snapshot_date, spot, (25, 40))
            
            if iv_near is None or iv_medium is None:
                continue
            
            records.append({
                'date': snapshot_date,
                'spot': spot,
                'iv_near': iv_near,
                'iv_medium': iv_medium,
                'term_slope': iv_medium - iv_near
            })
        except Exception:
            continue
    
    if not records:
        print("   Insufficient data")
        return None
    
    df_ts = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    
    # Expected move (1 standard deviation)
    df_ts['em_near'] = df_ts['spot'] * df_ts['iv_near'] * np.sqrt(1/252)
    df_ts['em_medium'] = df_ts['spot'] * df_ts['iv_medium'] * np.sqrt(1/252)
    
    # Forward returns
    for window in FORWARD_WINDOWS:
        df_ts[f'fwd_ret_{window}d'] = df_ts['spot'].shift(-window) / df_ts['spot'] - 1
    
    # Containment analysis
    df_ts['contained_near'] = abs(df_ts['fwd_ret_1d']) <= (df_ts['em_near'] / df_ts['spot'])
    df_ts['contained_medium'] = abs(df_ts['fwd_ret_1d']) <= (df_ts['em_medium'] / df_ts['spot'])
    
    valid = df_ts.dropna(subset=['contained_near', 'contained_medium'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    print(f"\n   1-Sigma Containment (1-day):")
    print(f"   Near-term IV (7 DTE):    {valid['contained_near'].mean()*100:.1f}%")
    print(f"   Medium-term IV (30 DTE): {valid['contained_medium'].mean()*100:.1f}%")
    print(f"   Theoretical (normal):    68.3%")
    
    # Term structure regime
    df_ts['regime'] = np.where(df_ts['term_slope'] > 0, 'CONTANGO', 'BACKWARDATION')
    
    print(f"\n   Forward Returns by Term Structure:")
    for regime in ['CONTANGO', 'BACKWARDATION']:
        subset = df_ts[df_ts['regime'] == regime]
        if len(subset) > 10:
            print(f"   {regime}: N={len(subset)}, Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%")
    
    return df_ts


# =============================================================================
# SECTION 2: DEALER GAMMA EXPOSURE
# =============================================================================

def calculate_dealer_gex(chain_df, ledger_df, spot):
    """Calculate aggregate dealer gamma exposure."""
    if ledger_df is None or chain_df is None:
        return None
    
    chain_df = chain_df.copy()
    ledger_df = ledger_df.copy()
    
    if 'exp_clean' not in chain_df.columns and 'exp_dt' in chain_df.columns:
        chain_df['exp_clean'] = chain_df['exp_dt'].dt.strftime('%Y-%m-%d')
    
    if 'r_idx' not in chain_df.columns:
        chain_df['r_idx'] = chain_df['option_type']
    
    merged = ledger_df.merge(
        chain_df[['strike', 'exp_clean', 'r_idx', 'gamma']].drop_duplicates(),
        on=['strike', 'exp_clean', 'r_idx'],
        how='inner'
    )
    
    if merged.empty or 'gamma' not in merged.columns:
        return None
    
    merged['gamma'] = pd.to_numeric(merged['gamma'], errors='coerce')
    merged = merged.dropna(subset=['gamma'])
    
    if merged.empty:
        return None
    
    merged['gex_contribution'] = merged['signed_vol'] * merged['gamma'] * 100 * spot / 1_000_000
    return merged['gex_contribution'].sum()


def analyze_gamma_exposure():
    """Analyze dealer gamma exposure and forward returns."""
    print("\n" + "="*80)
    print("DEALER GAMMA EXPOSURE (GEX) ANALYSIS")
    print("="*80)
    
    date_files = load_chain_files()
    dates = sorted(date_files.keys())
    records = []
    
    for date_str in tqdm(dates, desc="Calculating GEX"):
        try:
            filepath = os.path.join(CHAIN_DIR, date_files[date_str])
            df = pd.read_parquet(filepath)
            df = normalize_chain_df(df)
            
            snapshot_date = pd.to_datetime(date_str, format='%Y%m%d')
            spot = extract_spot_price(df)
            
            if spot is None:
                continue
            
            ledger = load_dealer_positioning(date_str)
            if ledger is None:
                continue
            
            gex = calculate_dealer_gex(df, ledger, spot)
            if gex is None:
                continue
            
            records.append({'date': snapshot_date, 'spot': spot, 'gex': gex})
        except Exception:
            continue
    
    if not records:
        print("   Insufficient positioning data")
        return None
    
    df_gex = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    df_gex['gex_regime'] = np.where(df_gex['gex'] > 0, 'POSITIVE', 'NEGATIVE')
    
    for window in FORWARD_WINDOWS:
        df_gex[f'fwd_ret_{window}d'] = df_gex['spot'].shift(-window) / df_gex['spot'] - 1
    
    valid = df_gex.dropna(subset=['fwd_ret_21d'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    
    print(f"\n   GEX Regime Distribution:")
    for regime in ['POSITIVE', 'NEGATIVE']:
        count = (valid['gex_regime'] == regime).sum()
        print(f"   {regime}: {count:,} days ({count/len(valid)*100:.1f}%)")
    
    print(f"\n   Forward Returns by GEX Regime:")
    for regime in ['POSITIVE', 'NEGATIVE']:
        subset = valid[valid['gex_regime'] == regime]
        if len(subset) >= 5:
            print(f"   {regime}: Avg 1D={subset['fwd_ret_1d'].mean()*100:+.2f}%, "
                  f"Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%, "
                  f"WR={( subset['fwd_ret_21d']>0).mean()*100:.1f}%")
    
    return df_gex


# =============================================================================
# SECTION 3: DEALER VANNA EXPOSURE
# =============================================================================

def calculate_dealer_vex(chain_df, ledger_df, spot):
    """Calculate aggregate dealer vanna exposure."""
    if ledger_df is None or chain_df is None:
        return None
    
    chain_df = chain_df.copy()
    ledger_df = ledger_df.copy()
    
    if 'exp_clean' not in chain_df.columns and 'exp_dt' in chain_df.columns:
        chain_df['exp_clean'] = chain_df['exp_dt'].dt.strftime('%Y-%m-%d')
    
    if 'r_idx' not in chain_df.columns:
        chain_df['r_idx'] = chain_df['option_type']
    
    if 'vanna' not in chain_df.columns:
        return None
    
    merged = ledger_df.merge(
        chain_df[['strike', 'exp_clean', 'r_idx', 'vanna']].drop_duplicates(),
        on=['strike', 'exp_clean', 'r_idx'],
        how='inner'
    )
    
    if merged.empty:
        return None
    
    merged['vanna'] = pd.to_numeric(merged['vanna'], errors='coerce')
    merged = merged.dropna(subset=['vanna'])
    
    if merged.empty:
        return None
    
    merged['vex_contribution'] = merged['signed_vol'] * merged['vanna'] * 100 * spot * 0.01 / 1_000_000
    return merged['vex_contribution'].sum()


def analyze_vanna_exposure():
    """Analyze dealer vanna exposure and forward returns."""
    print("\n" + "="*80)
    print("DEALER VANNA EXPOSURE (VEX) ANALYSIS")
    print("="*80)
    
    date_files = load_chain_files()
    dates = sorted(date_files.keys())
    records = []
    
    for date_str in tqdm(dates, desc="Calculating VEX"):
        try:
            filepath = os.path.join(CHAIN_DIR, date_files[date_str])
            df = pd.read_parquet(filepath)
            df = normalize_chain_df(df)
            
            snapshot_date = pd.to_datetime(date_str, format='%Y%m%d')
            spot = extract_spot_price(df)
            
            if spot is None:
                continue
            
            ledger = load_dealer_positioning(date_str)
            if ledger is None:
                continue
            
            vex = calculate_dealer_vex(df, ledger, spot)
            if vex is None:
                continue
            
            records.append({'date': snapshot_date, 'spot': spot, 'vex': vex})
        except Exception:
            continue
    
    if not records:
        print("   Insufficient positioning data")
        return None
    
    df_vex = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    df_vex['vex_regime'] = np.where(df_vex['vex'] > 0, 'POSITIVE', 'NEGATIVE')
    
    for window in FORWARD_WINDOWS:
        df_vex[f'fwd_ret_{window}d'] = df_vex['spot'].shift(-window) / df_vex['spot'] - 1
    
    valid = df_vex.dropna(subset=['fwd_ret_21d'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    
    print(f"\n   VEX Regime Distribution:")
    for regime in ['POSITIVE', 'NEGATIVE']:
        count = (valid['vex_regime'] == regime).sum()
        hedge = "Sell on IV rise" if regime == 'POSITIVE' else "Buy on IV rise"
        print(f"   {regime}: {count:,} days ({count/len(valid)*100:.1f}%) - {hedge}")
    
    print(f"\n   Forward Returns by VEX Regime:")
    for regime in ['POSITIVE', 'NEGATIVE']:
        subset = valid[valid['vex_regime'] == regime]
        if len(subset) >= 5:
            print(f"   {regime}: Avg 1D={subset['fwd_ret_1d'].mean()*100:+.2f}%, "
                  f"Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%, "
                  f"WR={( subset['fwd_ret_21d']>0).mean()*100:.1f}%")
    
    return df_vex


# =============================================================================
# SECTION 4: OPTIONS SKEW ANALYSIS
# =============================================================================

def calculate_6month_skew(df, snapshot_date, spot):
    """Calculate put-call skew at the 6-month tenor."""
    if 'exp_dt' not in df.columns or 'iv' not in df.columns:
        return None
    
    df = df.copy()
    df['dte'] = (df['exp_dt'] - snapshot_date).dt.days
    
    exp_candidates = df[(df['dte'] >= 150) & (df['dte'] <= 210)]['exp_dt'].dropna().unique()
    if len(exp_candidates) == 0:
        exp_candidates = df[(df['dte'] >= 120) & (df['dte'] <= 250)]['exp_dt'].dropna().unique()
    if len(exp_candidates) == 0:
        return None
    
    target_exp = min(exp_candidates, key=lambda x: abs((x - snapshot_date).days - 180))
    exp_df = df[df['exp_dt'] == target_exp].copy()
    
    calls = exp_df[(exp_df['option_type'] == 'C') & (exp_df['iv'] > 0.01) & (exp_df['iv'] < 2.0)]
    puts = exp_df[(exp_df['option_type'] == 'P') & (exp_df['iv'] > 0.01) & (exp_df['iv'] < 2.0)]
    
    if len(calls) < 3 or len(puts) < 3:
        return None
    
    call_target, put_target = spot * 1.05, spot * 0.95
    
    calls['dist'] = abs(calls['strike'].astype(float) - call_target)
    puts['dist'] = abs(puts['strike'].astype(float) - put_target)
    
    return puts.nsmallest(1, 'dist')['iv'].iloc[0] - calls.nsmallest(1, 'dist')['iv'].iloc[0]


def analyze_skew_signals():
    """Analyze 6-month skew z-scores and forward returns."""
    print("\n" + "="*80)
    print("6-MONTH OPTIONS SKEW ANALYSIS")
    print("="*80)
    
    date_files = load_chain_files()
    dates = sorted(date_files.keys())
    records = []
    
    for date_str in tqdm(dates, desc="Calculating skew"):
        try:
            filepath = os.path.join(CHAIN_DIR, date_files[date_str])
            df = pd.read_parquet(filepath)
            df = normalize_chain_df(df)
            
            snapshot_date = pd.to_datetime(date_str, format='%Y%m%d')
            spot = extract_spot_price(df)
            
            if spot is None:
                continue
            
            skew = calculate_6month_skew(df, snapshot_date, spot)
            if skew is None:
                continue
            
            records.append({'date': snapshot_date, 'spot': spot, 'skew': skew})
        except Exception:
            continue
    
    if not records:
        print("   Insufficient data")
        return None
    
    df_skew = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    
    # Z-score
    df_skew['skew_zscore'] = (
        (df_skew['skew'] - df_skew['skew'].rolling(ZSCORE_LOOKBACK, min_periods=60).mean()) /
        df_skew['skew'].rolling(ZSCORE_LOOKBACK, min_periods=60).std()
    )
    
    for window in FORWARD_WINDOWS:
        df_skew[f'fwd_ret_{window}d'] = df_skew['spot'].shift(-window) / df_skew['spot'] - 1
    
    df_skew['skew_regime'] = 'NEUTRAL'
    df_skew.loc[df_skew['skew_zscore'] > 1.5, 'skew_regime'] = 'HIGH'
    df_skew.loc[df_skew['skew_zscore'] < -1.5, 'skew_regime'] = 'LOW'
    
    valid = df_skew.dropna(subset=['skew_zscore', 'fwd_ret_21d'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    
    print(f"\n   Forward Returns by Skew Regime:")
    for regime in ['HIGH', 'NEUTRAL', 'LOW']:
        subset = valid[valid['skew_regime'] == regime]
        if len(subset) >= 5:
            print(f"   {regime}: N={len(subset)}, Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%, "
                  f"WR={( subset['fwd_ret_21d']>0).mean()*100:.1f}%")
    
    return df_skew


# =============================================================================
# SECTION 5: IV RANK ANALYSIS
# =============================================================================

def load_master_signals():
    """Load pre-computed master signals file."""
    if not os.path.exists(SIGNAL_FILE):
        return None
    try:
        df = pd.read_csv(SIGNAL_FILE)
        df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
        return df[df['ticker'] == TICKER].copy()
    except Exception:
        return None


def analyze_iv_rank():
    """Analyze forward returns conditioned on IV Rank regime."""
    print("\n" + "="*80)
    print("IMPLIED VOLATILITY RANK ANALYSIS")
    print("="*80)
    
    df = load_master_signals()
    
    if df is None or df.empty or 'iv_rank' not in df.columns:
        print("   Master signals file not available")
        return None
    
    df = df.sort_values('date').reset_index(drop=True)
    for window in FORWARD_WINDOWS:
        if f'fwd_ret_{window}d' not in df.columns:
            df[f'fwd_ret_{window}d'] = df['spot'].shift(-window) / df['spot'] - 1
    
    df['iv_rank_regime'] = pd.cut(
        df['iv_rank'],
        bins=[-0.01, 0.25, 0.75, 1.01],
        labels=['LOW', 'MID', 'HIGH']
    )
    
    valid = df.dropna(subset=['iv_rank', 'fwd_ret_21d'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    
    print(f"\n   Forward Returns by IV Rank Regime:")
    for regime in ['LOW', 'MID', 'HIGH']:
        subset = valid[valid['iv_rank_regime'] == regime]
        if len(subset) >= 5:
            print(f"   {regime}: N={len(subset)}, Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%, "
                  f"WR={(subset['fwd_ret_21d']>0).mean()*100:.1f}%")
    
    return df


# =============================================================================
# SECTION 6: VOLATILITY RISK PREMIUM ANALYSIS
# =============================================================================

def analyze_vrp():
    """Analyze forward returns conditioned on Volatility Risk Premium."""
    print("\n" + "="*80)
    print("VOLATILITY RISK PREMIUM (VRP) ANALYSIS")
    print("="*80)
    
    df = load_master_signals()
    
    if df is None or df.empty or 'vrp' not in df.columns:
        print("   Master signals file not available")
        return None
    
    df = df.sort_values('date').reset_index(drop=True)
    for window in FORWARD_WINDOWS:
        if f'fwd_ret_{window}d' not in df.columns:
            df[f'fwd_ret_{window}d'] = df['spot'].shift(-window) / df['spot'] - 1
    
    df['vrp_regime'] = np.where(df['vrp'] > 0, 'POSITIVE', 'NEGATIVE')
    
    valid = df.dropna(subset=['vrp', 'fwd_ret_21d'])
    
    print(f"\n   Period: {valid['date'].min():%Y-%m-%d} to {valid['date'].max():%Y-%m-%d}")
    print(f"   Days: {len(valid):,}")
    
    print(f"\n   Forward Returns by VRP Regime:")
    for regime in ['POSITIVE', 'NEGATIVE']:
        subset = valid[valid['vrp_regime'] == regime]
        if len(subset) >= 5:
            desc = "IV > RV" if regime == 'POSITIVE' else "IV < RV"
            print(f"   {regime} ({desc}): N={len(subset)}, Avg 21D={subset['fwd_ret_21d'].mean()*100:+.2f}%, "
                  f"WR={(subset['fwd_ret_21d']>0).mean()*100:.1f}%")
    
    return df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_full_analysis():
    """Execute exploratory signal analysis."""
    
    print("\n" + "#"*80)
    print("#" + "SUPPLEMENTARY: ALPHA SIGNAL EXPLORATION".center(78) + "#")
    print("#" + f"Ticker: {TICKER}".center(78) + "#")
    print("#"*80)
    
    results = {}
    results['term_structure'] = analyze_expected_move_term_structure()
    results['gex'] = analyze_gamma_exposure()
    results['vex'] = analyze_vanna_exposure()
    results['skew'] = analyze_skew_signals()
    results['iv_rank'] = analyze_iv_rank()
    results['vrp'] = analyze_vrp()
    
    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)
    print("\nThis file demonstrates the exploratory process for discovering")
    print("alpha signals. Refer to the main paper for full methodology.")
    
    return results


if __name__ == "__main__":
    run_full_analysis()
