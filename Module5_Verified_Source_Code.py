import pandas as pd,numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
p='/mnt/data/Superstore_Orders_Cleaned(1).csv'; df=pd.read_csv(p);df['Order Date']=pd.to_datetime(df['Order Date'],errors='coerce');df=df.dropna(subset=['Order Date']);df=df[df['Order Date']<=pd.Timestamp('2026-11-09')].copy();print('filtered',len(df));print('future',10194-len(df));
for name,v in [('Order_Year',df['Order Date'].dt.year),('Order_Month',df['Order Date'].dt.month),('Order_Day',df['Order Date'].dt.day),('Order_DayOfWeek',df['Order Date'].dt.dayofweek)]:df[name]=v
df=df.sort_values('Order Date').reset_index(drop=True);num=['Quantity','Discount','Order_Year','Order_Month','Order_Day','Order_DayOfWeek'];cat=['Category','Sub-Category','Region','Ship Mode','Segment'];X=df[num+cat];y=df['Sales'];a=int(len(df)*.7);b=int(len(df)*.85);Xt,Xv,Xs=X.iloc[:a],X.iloc[a:b],X.iloc[b:];yt,yv,ys=y.iloc[:a],y.iloc[a:b],y.iloc[b:];print('splits',len(Xt),len(Xv),len(Xs));prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('enc',OneHotEncoder(handle_unknown='ignore'))]),cat)]);best=(1e30,None)
for depth in [4,6,8,10,12]:
 m=Pipeline([('prep',prep),('model',DecisionTreeRegressor(max_depth=depth,min_samples_leaf=5,random_state=42))]);m.fit(Xt,yt);mae=mean_absolute_error(yv,m.predict(Xv));print('depth',depth,'val_mae',mae);best=min(best,(mae,depth))
print('best',best)
for name,model in [('Linear',LinearRegression()),('Tree',DecisionTreeRegressor(max_depth=best[1],min_samples_leaf=5,random_state=42)),('Tree8',DecisionTreeRegressor(max_depth=8,min_samples_leaf=5,random_state=42))]:
 m=Pipeline([('prep',prep),('model',model)]);m.fit(X.iloc[:b],y.iloc[:b]);pred=m.predict(Xs);print(name,'MAE',mean_absolute_error(ys,pred),'RMSE',np.sqrt(mean_squared_error(ys,pred)),'R2',r2_score(ys,pred))
