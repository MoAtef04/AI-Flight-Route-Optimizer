"""Retrain and export all model artifacts from the raw route datasets.

Expected raw files:
- data/raw/nav_waypoints.xlsx
- data/raw/airways_extract.xlsx
- data/raw/openflights_airports_clean.xlsx

Outputs:
- models/best_time_model.joblib
- models/best_fuel_proxy_model.joblib
- models/route_graph.joblib
- models/feature_columns.json
- models/model_metrics.json
- models/route_config.json
- data/reference/airport_lookup.csv
- reports/model_results.csv
"""

import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import BallTree
from sklearn.base import clone

warnings.filterwarnings('ignore')
RANDOM_STATE=42
BASE_TRUE_AIRSPEED_KMH=800.0
AI_ROUTE_WEIGHTS={'distance':0.10,'time':0.20,'fuel':0.40,'weather':0.25,'congestion':0.05}
project_root = Path(__file__).resolve().parents[1]
base = project_root / 'data' / 'raw'
out = project_root
models_dir = out / 'models'; models_dir.mkdir(parents=True, exist_ok=True)
ref_dir = out / 'data' / 'reference'; ref_dir.mkdir(parents=True, exist_ok=True)
reports_dir = out / 'reports'; reports_dir.mkdir(parents=True, exist_ok=True)
(out / 'data' / 'sample').mkdir(parents=True, exist_ok=True)

def standardize_columns(df):
    df=df.copy(); df.columns=df.columns.astype(str).str.strip().str.lower().str.replace(' ', '_', regex=False); return df

def first_existing_column(df,candidates,required=True,df_name='dataframe'):
    norm=[]
    for c in candidates:
        norm.append(str(c)); norm.append(str(c).strip().lower().replace(' ','_'))
    for c in norm:
        if c in df.columns: return c
    if required: raise ValueError(f'Missing columns {candidates} in {df_name}')
    return None

def haversine_km(lat1,lon1,lat2,lon2):
    R=6371.0
    lat1=np.radians(lat1); lon1=np.radians(lon1); lat2=np.radians(lat2); lon2=np.radians(lon2)
    dlat=lat2-lat1; dlon=lon2-lon1
    a=np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))

def calculate_bearing(lat1,lon1,lat2,lon2):
    lat1=np.radians(lat1); lat2=np.radians(lat2); diff_lon=np.radians(lon2-lon1)
    x=np.sin(diff_lon)*np.cos(lat2)
    y=np.cos(lat1)*np.sin(lat2)-np.sin(lat1)*np.cos(lat2)*np.cos(diff_lon)
    return (np.degrees(np.arctan2(x,y))+360)%360

def normalize_series(s):
    s=pd.to_numeric(s, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0)
    mn=float(s.min()) if len(s) else 0.0; mx=float(s.max()) if len(s) else 0.0
    if abs(mx-mn)<1e-12: return pd.Series(0.0,index=s.index)
    return (s-mn)/(mx-mn)

def calculate_segment_performance(dist,bearing,w_speed,w_dir):
    dist=float(dist) if pd.notna(dist) else 0.0; bearing=float(bearing) if pd.notna(bearing) else 0.0
    w_speed=float(w_speed) if pd.notna(w_speed) else 0.0; w_dir=float(w_dir) if pd.notna(w_dir) else 0.0
    angle=np.deg2rad(w_dir-bearing)
    h=w_speed*np.cos(angle); c=w_speed*np.sin(angle)
    eff=max(BASE_TRUE_AIRSPEED_KMH-h,100.0)
    time_h=dist/eff if eff>0 else 0.0
    fuel=dist*(1.0+max(h,0)/120.0+abs(c)/300.0)
    return h,c,eff,time_h,fuel

print('Loading files...')

required_files = [
    base / 'nav_waypoints.xlsx',
    base / 'airways_extract.xlsx',
    base / 'openflights_airports_clean.xlsx',
]
missing_files = [str(path) for path in required_files if not path.exists()]
if missing_files:
    raise FileNotFoundError(
        'Missing raw dataset files. Add them to data/raw/ before retraining:\n' + '\n'.join(missing_files)
    )

waypoints=standardize_columns(pd.read_excel(base / 'nav_waypoints.xlsx'))
airways=standardize_columns(pd.read_excel(base / 'airways_extract.xlsx'))
airports=standardize_columns(pd.read_excel(base / 'openflights_airports_clean.xlsx'))

WP_ID_COL=first_existing_column(waypoints,['id','waypoint_id','nav_waypoint_id'],df_name='waypoints')
WP_LAT_COL=first_existing_column(waypoints,['lat','latitude'],df_name='waypoints')
WP_LON_COL=first_existing_column(waypoints,['lon','lng','longitude'],df_name='waypoints')
WP_REGION_COL=first_existing_column(waypoints,['region','country_code','fir'],False,df_name='waypoints')
WP_NAME_COL=first_existing_column(waypoints,['name','ident','waypoint','fix','code'],False,df_name='waypoints')
AW_FROM_COL=first_existing_column(airways,['from_nav_waypoint_id','from_waypoint_id','from_id','source','from'],df_name='airways')
AW_TO_COL=first_existing_column(airways,['to_nav_waypoint_id','to_waypoint_id','to_id','target','to'],df_name='airways')
AW_DIR_COL=first_existing_column(airways,['direction','dir'],False,df_name='airways')
AP_LAT_COL=first_existing_column(airports,['latitude','lat'],df_name='airports')
AP_LON_COL=first_existing_column(airports,['longitude','lon','lng'],df_name='airports')
AP_NAME_COL=first_existing_column(airports,['name','airport_name'],False,df_name='airports')
AP_CITY_COL=first_existing_column(airports,['city'],False,df_name='airports')
AP_COUNTRY_COL=first_existing_column(airports,['country'],False,df_name='airports')
AP_IATA_COL=first_existing_column(airports,['iata','iata_code'],False,df_name='airports')
AP_ICAO_COL=first_existing_column(airports,['icao','icao_code'],False,df_name='airports')

waypoints_std=waypoints.copy()
waypoints_std['wp_id']=pd.to_numeric(waypoints_std[WP_ID_COL],errors='coerce')
waypoints_std['wp_lat']=pd.to_numeric(waypoints_std[WP_LAT_COL],errors='coerce')
waypoints_std['wp_lon']=pd.to_numeric(waypoints_std[WP_LON_COL],errors='coerce')
waypoints_std['wp_region']=waypoints_std[WP_REGION_COL].astype(str) if WP_REGION_COL else 'UNKNOWN'
waypoints_std['wp_name']=waypoints_std[WP_NAME_COL].astype(str) if WP_NAME_COL else waypoints_std['wp_id'].astype(str)
waypoints_std=waypoints_std.dropna(subset=['wp_id','wp_lat','wp_lon']).copy(); waypoints_std['wp_id']=waypoints_std['wp_id'].astype(int)
regions=['HE','OE','OM','OT','OB','OK','OO','OY','OJ','OL','OS','OR','OI','LL','LT']
if WP_REGION_COL:
    waypoints_me=waypoints_std[waypoints_std['wp_region'].isin(regions)].copy()
    if len(waypoints_me)<20: waypoints_me=waypoints_std.copy()
else: waypoints_me=waypoints_std.copy()

airways_std=airways.copy()
airways_std['from_wp_id']=pd.to_numeric(airways_std[AW_FROM_COL], errors='coerce')
airways_std['to_wp_id']=pd.to_numeric(airways_std[AW_TO_COL], errors='coerce')
airways_std['direction_std']=airways_std[AW_DIR_COL].astype(str).str.upper() if AW_DIR_COL else ''
airways_std=airways_std.dropna(subset=['from_wp_id','to_wp_id']).copy(); airways_std['from_wp_id']=airways_std['from_wp_id'].astype(int); airways_std['to_wp_id']=airways_std['to_wp_id'].astype(int)
me_ids=set(waypoints_me['wp_id'].astype(int))
airways_me=airways_std[airways_std['from_wp_id'].isin(me_ids) & airways_std['to_wp_id'].isin(me_ids)].copy()
if len(airways_me)<20:
    all_ids=set(waypoints_std['wp_id'].astype(int))
    airways_me=airways_std[airways_std['from_wp_id'].isin(all_ids)&airways_std['to_wp_id'].isin(all_ids)].copy()
    waypoints_me=waypoints_std.copy()

from_wp=waypoints_me[['wp_id','wp_lat','wp_lon','wp_name','wp_region']].rename(columns={'wp_id':'from_wp_id','wp_lat':'from_lat_wp','wp_lon':'from_lon_wp','wp_name':'from_wp_name','wp_region':'from_region'})
to_wp=waypoints_me[['wp_id','wp_lat','wp_lon','wp_name','wp_region']].rename(columns={'wp_id':'to_wp_id','wp_lat':'to_lat_wp','wp_lon':'to_lon_wp','wp_name':'to_wp_name','wp_region':'to_region'})
segments=airways_me.merge(from_wp,on='from_wp_id',how='inner').merge(to_wp,on='to_wp_id',how='inner')
segments=segments.dropna(subset=['from_lat_wp','from_lon_wp','to_lat_wp','to_lon_wp']).copy()
segments=segments[segments['from_wp_id']!=segments['to_wp_id']].drop_duplicates(subset=['from_wp_id','to_wp_id']).reset_index(drop=True)
segments['distance_km']=haversine_km(segments['from_lat_wp'],segments['from_lon_wp'],segments['to_lat_wp'],segments['to_lon_wp'])
segments=segments[segments['distance_km']>0.01].copy()
segments['route_bearing']=calculate_bearing(segments['from_lat_wp'],segments['from_lon_wp'],segments['to_lat_wp'],segments['to_lon_wp'])
segments['mid_lat']=(segments['from_lat_wp']+segments['to_lat_wp'])/2; segments['mid_lon']=(segments['from_lon_wp']+segments['to_lon_wp'])/2
# fallback weather deterministic constants from notebook disabled API path
segments['wind_speed_kmh']=30.0; segments['wind_dir_deg']=270.0
perf=segments.apply(lambda r: calculate_segment_performance(r.distance_km, r.route_bearing, r.wind_speed_kmh, r.wind_dir_deg), axis=1, result_type='expand')
segments[['headwind_kmh','crosswind_kmh','effective_speed_kmh','time_hours','fuel_proxy']]=perf
segments['weather_penalty']=normalize_series(np.clip(segments['headwind_kmh'],0,None)+0.35*np.abs(segments['crosswind_kmh']))
segments['congestion_proxy']=normalize_series(segments.groupby('from_wp_id')['to_wp_id'].transform('count'))
segments['norm_distance']=normalize_series(segments['distance_km']); segments['norm_time']=normalize_series(segments['time_hours']); segments['norm_fuel']=normalize_series(segments['fuel_proxy'])
segments['smart_cost']=AI_ROUTE_WEIGHTS['distance']*segments['norm_distance']+AI_ROUTE_WEIGHTS['time']*segments['norm_time']+AI_ROUTE_WEIGHTS['fuel']*segments['norm_fuel']+AI_ROUTE_WEIGHTS['weather']*segments['weather_penalty']+AI_ROUTE_WEIGHTS['congestion']*segments['congestion_proxy']
print('Segments:', segments.shape)

ml_features=['distance_km','route_bearing','wind_speed_kmh','wind_dir_deg','headwind_kmh','crosswind_kmh','effective_speed_kmh','congestion_proxy','weather_penalty']
ml_data=segments[ml_features+['time_hours','fuel_proxy']].replace([np.inf,-np.inf], np.nan).dropna()
X_train,X_test,y_t_train,y_t_test=train_test_split(ml_data[ml_features], ml_data['time_hours'], test_size=0.2, random_state=RANDOM_STATE)
_,_,y_f_train,y_f_test=train_test_split(ml_data[ml_features], ml_data['fuel_proxy'], test_size=0.2, random_state=RANDOM_STATE)
models={
    'Linear Regression':Pipeline([('scaler',StandardScaler()),('model',LinearRegression())]),
    'Random Forest':RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'Gradient Boosting':GradientBoostingRegressor(random_state=RANDOM_STATE, n_estimators=100),
}
def get_best(xtr,xte,ytr,yte,label):
    best=None; best_n=None; best_rmse=float('inf'); rows=[]
    for name,m in models.items():
        inst=clone(m); inst.fit(xtr,ytr); p=inst.predict(xte); rmse=float(np.sqrt(mean_squared_error(yte,p)))
        rows.append({'Target':label,'Model':name,'MAE':float(mean_absolute_error(yte,p)),'RMSE':rmse,'R2':float(r2_score(yte,p))})
        if rmse<best_rmse: best_rmse=rmse; best=inst; best_n=name
    return pd.DataFrame(rows), best, best_n

t_res,best_time_model,best_time_model_name=get_best(X_train,X_test,y_t_train,y_t_test,'Time')
f_res,best_fuel_model,best_fuel_model_name=get_best(X_train,X_test,y_f_train,y_f_test,'Fuel Proxy')
ml_results=pd.concat([t_res,f_res],ignore_index=True)
segments['ml_pred_time_hours']=pd.Series(best_time_model.predict(segments[ml_features]),index=segments.index).fillna(segments['time_hours']).clip(lower=0.001)
segments['ml_pred_fuel_proxy']=pd.Series(best_fuel_model.predict(segments[ml_features]),index=segments.index).fillna(segments['fuel_proxy']).clip(lower=0.001)
segments['norm_ml_time']=normalize_series(segments['ml_pred_time_hours']); segments['norm_ml_fuel']=normalize_series(segments['ml_pred_fuel_proxy'])
segments['ml_smart_cost']=AI_ROUTE_WEIGHTS['distance']*segments['norm_distance']+AI_ROUTE_WEIGHTS['time']*segments['norm_ml_time']+AI_ROUTE_WEIGHTS['fuel']*segments['norm_ml_fuel']+AI_ROUTE_WEIGHTS['weather']*segments['weather_penalty']+AI_ROUTE_WEIGHTS['congestion']*segments['congestion_proxy']
print('Best', best_time_model_name, best_fuel_model_name)
print(ml_results.to_string(index=False))

def get_edge_data(row, is_reverse=False):
    dist=float(row['distance_km']); w_speed=float(row.get('wind_speed_kmh',0)); w_dir=float(row.get('wind_dir_deg',0)); cong=float(row.get('congestion_proxy',0)); weat=float(row.get('weather_penalty',0))
    if is_reverse:
        bearing=(float(row['route_bearing'])+180)%360
        h,c,eff,time_h,f_proxy=calculate_segment_performance(dist,bearing,w_speed,w_dir)
        ml_time, ml_fuel = time_h, f_proxy
    else:
        bearing=float(row['route_bearing']); h=float(row['headwind_kmh']); c=float(row['crosswind_kmh']); time_h=float(row['time_hours']); f_proxy=float(row['fuel_proxy']); ml_time=float(row.get('ml_pred_time_hours',time_h)); ml_fuel=float(row.get('ml_pred_fuel_proxy',f_proxy))
    w=AI_ROUTE_WEIGHTS
    ml_cost=w['distance']*(dist/1000.0)+w['time']*(ml_time*2.0)+w['fuel']*(ml_fuel/500.0)+w['weather']*weat+w['congestion']*cong
    return {'distance_km':dist,'time_hours':time_h,'fuel_proxy':f_proxy,'ml_pred_time_hours':ml_time,'ml_pred_fuel_proxy':ml_fuel,'wind_speed_kmh':w_speed,'wind_dir_deg':w_dir,'headwind_kmh':h,'crosswind_kmh':c,'route_bearing':bearing,'ml_smart_cost':ml_cost,'congestion_proxy':cong,'weather_penalty':weat}

G=nx.DiGraph()
for _,wp in waypoints_me.dropna(subset=['wp_id','wp_lat','wp_lon']).iterrows():
    G.add_node(int(wp['wp_id']), pos=(float(wp['wp_lat']),float(wp['wp_lon'])), name=str(wp.get('wp_name','')))
for _,row in segments.iterrows():
    u=int(row['from_wp_id']); v=int(row['to_wp_id'])
    if u in G.nodes and v in G.nodes:
        G.add_edge(u,v,**get_edge_data(row,False))
        if str(row.get('direction_std','')).upper() in ['B','BOTH','BI','']:
            G.add_edge(v,u,**get_edge_data(row,True))
scc=max(nx.strongly_connected_components(G), key=len); G_route=G.subgraph(scc).copy()
print('Graph', G_route.number_of_nodes(), G_route.number_of_edges())

# airport lookup
airport_search_df=airports.copy()
airport_search_df['ap_lat']=pd.to_numeric(airport_search_df[AP_LAT_COL], errors='coerce')
airport_search_df['ap_lon']=pd.to_numeric(airport_search_df[AP_LON_COL], errors='coerce')
airport_search_df=airport_search_df.dropna(subset=['ap_lat','ap_lon']).reset_index(drop=True)
def val(row,col): return '' if col is None else str(row.get(col,'')).strip()
def make_label(row):
    name=val(row,AP_NAME_COL); city=val(row,AP_CITY_COL); country=val(row,AP_COUNTRY_COL); iata=val(row,AP_IATA_COL); icao=val(row,AP_ICAO_COL)
    codes='/'.join([c for c in [icao,iata] if c and c.lower()!='nan' and c!='\\N'])
    place=', '.join([p for p in [city,country] if p and p.lower()!='nan' and p!='\\N'])
    label=name if name and name.lower()!='nan' and name!='\\N' else 'Airport'
    if place: label += f' — {place}'
    if codes: label += f' ({codes})'
    return label
airport_search_df['location_label']=airport_search_df.apply(make_label, axis=1)
airport_search_df['search_text']=airport_search_df.apply(lambda row: ' '.join([val(row,AP_NAME_COL),val(row,AP_CITY_COL),val(row,AP_COUNTRY_COL),val(row,AP_IATA_COL),val(row,AP_ICAO_COL), str(row.get('location_label',''))]).lower(), axis=1)
lookup_cols=['location_label','search_text','ap_lat','ap_lon'] + [c for c in [AP_NAME_COL,AP_CITY_COL,AP_COUNTRY_COL,AP_IATA_COL,AP_ICAO_COL] if c]
airport_search_df[lookup_cols].to_csv(ref_dir/'airport_lookup.csv', index=False)

# save artifacts
joblib.dump(best_time_model, models_dir/'best_time_model.joblib')
joblib.dump(best_fuel_model, models_dir/'best_fuel_proxy_model.joblib')
joblib.dump(G_route, models_dir/'route_graph.joblib')
with open(models_dir/'feature_columns.json','w') as f: json.dump(ml_features,f,indent=2)
metrics={
    'best_time_model': best_time_model_name,
    'best_fuel_proxy_model': best_fuel_model_name,
    'model_results': ml_results.to_dict(orient='records'),
    'training_rows': int(len(ml_data)),
    'segments': int(len(segments)),
    'graph_nodes': int(G_route.number_of_nodes()),
    'graph_edges': int(G_route.number_of_edges()),
    'weather_source': 'fallback estimated weather (live API disabled during artifact generation)'
}
with open(models_dir/'model_metrics.json','w') as f: json.dump(metrics,f,indent=2)
with open(models_dir/'route_config.json','w') as f: json.dump({'random_state':RANDOM_STATE,'base_true_airspeed_kmh':BASE_TRUE_AIRSPEED_KMH,'ai_route_weights':AI_ROUTE_WEIGHTS},f,indent=2)
ml_results.to_csv(reports_dir/'model_results.csv', index=False)
segments.head(200).to_csv(out/'data'/'sample'/'segments_sample.csv', index=False)
waypoints_me.head(200).to_csv(out/'data'/'sample'/'waypoints_sample.csv', index=False)
airports.head(200).to_csv(out/'data'/'sample'/'airports_sample.csv', index=False)
print('Saved artifacts to', out)
