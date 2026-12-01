import sympy as sp
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats as sp_stats
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_score
from matplotlib.colors import TwoSlopeNorm
import matplotlib.dates as mdates
from pandas.api.types import is_numeric_dtype


###########################################
## constructing function
###########################################

def GB(LFMC_df,staticvars, weathervars, spectralvars, nominal, NDVI_Thresh):
    def dfclean(LFMC_df):
    
        ###########################################
        ## Cleaning up data
        ###########################################
        LFMC_df.DATE = pd.to_datetime(LFMC_df.DATE)
        group_cols = ['DATE', 'SITENAME', 'SPECIES']   # <- change 'SPECIES' to your actual species column name
        
        n_before = len(LFMC_df)
        
        num_cols = LFMC_df.select_dtypes(include='number').columns.difference(group_cols)
        other_cols = LFMC_df.columns.difference(group_cols).difference(num_cols)
        
        agg_dict = {c: 'mean' for c in num_cols}
        agg_dict.update({c: 'first' for c in other_cols})
        
        LFMC_df = (
            LFMC_df
            .groupby(group_cols, as_index=False, dropna=False)
            .agg(agg_dict)
            .round(4)
        )
        decimals = 4
        LFMC_df.lat = LFMC_df.lat.round(decimals)
        LFMC_df.lon = LFMC_df.lon.round(decimals)
    
        # adding parameters
        ######################
    
        #Static Terrain
        TERR = pd.read_csv('LFMC_static_terrain_landcover_All.csv')
        TERR.lat = TERR.lat.round(decimals)
        TERR.lon = TERR.lon.round(decimals)
        
        #LTM Climate (by month)
        LTM_Clim = pd.read_csv('LFMC_static_weather_All.csv')
        LTM_Clim.month = LTM_Clim.month.astype(int)
        
        # Soil
        SMfolder = Path('AllSitesSMAP')
        
        SM = pd.concat(
            (pd.read_csv(f).assign(source_file=f.name) for f in SMfolder.glob("*.csv")),
            ignore_index=True,
        )
        SM.DATE = pd.to_datetime(SM.DATE)
        SMAP = SM[['sm_sfc_0','sm_rtz_0','sm_sfc_30','sm_rtz_30','sm_sfc_60','sm_rtz_60','SITENAME','DATE']]
        
        SOIL = pd.read_csv('LFMC_sites_soil.csv')
        SOIL.lat = SOIL.lat.round(decimals)
        SOIL.lon = SOIL.lon.round(decimals)
        SOIL= SOIL[['SITENAME','claytotal_r_0_cm_p','sandtotal_r_0_cm_p','silttotal_r_0_cm_p']]

        
        #Weather
        WTHR = pd.concat([
            pd.read_csv('lfmc_weather_2015-10-01_2019-10-01.csv'),
            pd.read_csv('lfmc_weather_2019-10-01_2023-02-01.csv')
        ])
            
        
        WTHR.DATE = pd.to_datetime(WTHR.DATE)
        WTHR = WTHR.drop_duplicates(subset=['lat', 'lon', 'DATE'])
        WTHR.lat = WTHR.lat.round(decimals)
        WTHR.lon = WTHR.lon.round(decimals)
        
        
        # merging
        
        df = pd.merge(LFMC_df, TERR, on='SITENAME', how='left')
        df = pd.merge(df, SOIL, on='SITENAME', how='left')
        df = pd.merge(df, LTM_Clim, on=['SITENAME','month'], how = 'left')
        df = pd.merge(df,SMAP, on = ['SITENAME','DATE'], how = 'left')
        df = pd.merge(df, WTHR, left_on=['lat_x','lon_x','DATE'], right_on=['lat','lon','DATE'], how = 'left')
        df = df.drop(columns=['\ufeffSORTID','lon_y','lat_y','lon_x','lat_x'])
        
        # additional processing
        ######################
        
        df = df[df['LFMC'] <= 250]
        
        df['DATE'] = pd.to_datetime(df['DATE'])
        # df = df[~df['DATE'].dt.month.isin([12,1,2])].copy()
  
        df['dayofyear'] = pd.to_datetime(df['DATE']).dt.dayofyear
        
        df['NDVI_0'] = (df.NIR_0-df.R_0)/(df.NIR_0+df.R_0)
        df['NDVI_30'] = (df.NIR_30-df.R_30)/(df.NIR_30+df.R_30)
        df['NDVI_60'] = (df.NIR_60-df.R_60)/(df.NIR_60+df.R_60)
        df['NDWI_0'] = (df.NIR_0-df.SW1_0)/(df.NIR_0+df.SW1_0)
        df['NDWI_30'] = (df.NIR_30-df.SW1_30)/(df.NIR_30+df.SW1_30)
        df['NDWI_60'] = (df.NIR_60-df.SW1_60)/(df.NIR_60+df.SW1_60)
        df = df[df['NDVI_0'] >= NDVI_Thresh]
        df['avgmeantemp'] = (df.avgmintemp+df.avgmaxtemp)/2
        
        df['avgVPD'] = (610.7*10**((7.5*df.avgmeantemp)/(237.3+df.avgmeantemp)))-df.avgwvp
        return df
    df = dfclean(LFMC_df)

    target_col = 'LFMC'
    numeric_cols = staticvars + weathervars + spectralvars
    nominal_cols = nominal
    feature_cols = numeric_cols + nominal_cols

    # --- Drop rows with any NaN in features or target ---
    cols_to_check = feature_cols + [target_col]
    df_clean = df.dropna(subset=cols_to_check)
    print(f"Rows before dropping NaNs: {len(df)}")
    print(f"Rows after dropping NaNs: {len(df_clean)}")
    
    # --- Chronological train/test split ---
    df_clean.index = df_clean.DATE
    
    np.random.seed(42)
    sites = df_clean['SITENAME'].unique()
    test_sites= np.random.choice(sites, size=int(len(sites) * 0.25), replace=False)
    
    train = df_clean[~df_clean['SITENAME'].isin(test_sites)]
    test = df_clean[df_clean['SITENAME'].isin(test_sites)]
    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]
    
    # --- Preprocessor ---
    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_cols),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal_cols)
    ])
    
    # --- Pipeline ---
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(
        n_estimators= 1000,         
        max_depth=6,#6
        learning_rate=0.05,#0.05
        min_samples_leaf=27,#27
        subsample=0.8,#0.8
        max_features=0.6,#0.6
        validation_fraction=0.15,
        n_iter_no_change=20,
        tol=1e-4,
        random_state=42,
    )),
    ])
    
    # --- Cross validation by site ---
    groups = df_clean['SITENAME']
    gkf = GroupKFold(n_splits=5)
    cv_scores = cross_val_score(
        pipeline,
        df_clean[feature_cols],
        df_clean[target_col],
        groups=groups,
        cv=gkf,
        scoring='r2',
        n_jobs=-1,
        verbose=1,
    )
    print(f"CV R2 scores: {np.round(cv_scores, 3)}")
    print(f"Mean R2: {cv_scores.mean():.3f}")
    print(f"Std R2: {cv_scores.std():.3f}")
    print(f"Min R2: {cv_scores.min():.3f}")
    print(f"Max R2: {cv_scores.max():.3f}")
    
    # --- Fit (on training data only) ---
    pipeline.fit(X_train, y_train)
    
    # --- Evaluate ---
    preds = pipeline.predict(X_test)
    train_preds = pipeline.predict(X_train)
    
    print(f"Train R2: {r2_score(y_train, train_preds):.3f}")
    print(f"Test R2: {r2_score(y_test, preds):.3f}")
    print(f"MAE: {mean_absolute_error(y_test, preds):.3f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.3f}")
    
    # --- Feature importances ---
    nom_features = pipeline.named_steps["preprocessor"] \
                            .named_transformers_["nom"] \
                            .get_feature_names_out(nominal_cols)
    all_features = np.concatenate([numeric_cols, nom_features])
    
    importances = pd.Series(
        pipeline.named_steps["model"].feature_importances_,
        index=all_features
    ).sort_values(ascending=False)
    
    print("\nFeature importances:")
    print(importances.head(20))
    print(f"y_train mean: {y_train.mean():.2f}, std: {y_train.std():.2f}")
    print(f"y_test mean: {y_test.mean():.2f}, std: {y_test.std():.2f}")

    results = test.reset_index(drop=True)[['SITENAME', 'DATE','FUNCTIONALTYPE']].copy()
    results['LFMC_actual'] = y_test.values
    results['LFMC_pred'] = preds

    return results

def GB_Scatter(df, site=None, actual_col='LFMC_actual', pred_col='LFMC_pred',
               color_col=None, cmap='viridis', title="LFMC Model Results"):
    d = df if site is None else df[df.SITENAME == site]

    fig, ax = plt.subplots(figsize=(10, 10))

    if len(d) < 2:
        ax.set_title(f"{title}\n(insufficient data, n = {len(d)})")
        plt.show()
        return

    y_true, y_pred = d[actual_col].values, d[pred_col].values

    # Stats
    n = len(d)
    bias = np.mean(y_pred - y_true)
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    r, _ = sp_stats.pearsonr(y_pred, y_true)
    r2_corr = r ** 2
    r2_1to1 = 1 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - y_true.mean()) ** 2)

    # Points
    if color_col is None:
        ax.scatter(y_pred, y_true, alpha=0.65, color='royalblue',
                   edgecolor='silver', linewidth=0.3)
    elif is_numeric_dtype(d[color_col]):
        sc = ax.scatter(y_pred, y_true, c=d[color_col].values, cmap=cmap,
                        alpha=0.65, edgecolor='silver', linewidth=0.3)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
        cbar.set_label(color_col, fontsize=13)
    else:
        for label, grp in d.groupby(color_col):
            ax.scatter(grp[pred_col], grp[actual_col], alpha=0.65, label=label,
                       edgecolor='silver', linewidth=0.3)

    # 1:1 line
    lo, hi = min(y_pred.min(), y_true.min()), max(y_pred.max(), y_true.max())
    ax.plot([lo, hi], [lo, hi], 'k--', label='1:1 line')

    ax.set_xlabel('My Model Predicted LFMC (GBM)', fontsize=15)
    ax.set_ylabel('Actual LFMC', fontsize=15)
    ax.set_title(title, fontsize=18)

    stats_text = (f"n = {n}\nRMSE = {rmse:.1f}\nBias = {bias:.1f}\n"
                  f"R² (corr) = {r2_corr:.3f}\nR² (1:1) = {r2_1to1:.3f}")
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.show()


print("updated")
