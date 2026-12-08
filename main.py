from common import *
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

URL="https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
FEATURES=["hr","workingday","holiday","temp","hum","windspeed","dow_sin","dow_cos","year_trend","season_sin","season_cos"]

def features(x):
    d=pd.to_datetime(x.dteday)
    x=x.assign(date=d+pd.to_timedelta(x.hr,unit="h"))
    x["dow_sin"]=np.sin(2*np.pi*d.dt.dayofweek/7)
    x["dow_cos"]=np.cos(2*np.pi*d.dt.dayofweek/7)
    x["year_trend"]=(d-pd.Timestamp("2011-01-01")).dt.days
    x["season_sin"]=np.sin(2*np.pi*d.dt.dayofyear/365.25)
    x["season_cos"]=np.cos(2*np.pi*d.dt.dayofyear/365.25)
    return x.sort_values("date")

def evaluate_policy(y,c,rate=15,penalty=2,throughput=45):
    if min(rate,penalty)<0 or throughput<=0: raise ValueError("Costs must be nonnegative, throughput positive")
    y,c=np.asarray(y),np.asarray(c)
    if np.any(c<0) or np.any(y<0): raise ValueError("Capacity and demand cannot be negative")
    shortfall=np.maximum(y-c*throughput,0)
    return {"total_agent_hours":int(c.sum()),"unserved_demand_proxy":int(shortfall.sum()),
        "cost_proxy":round(float((rate*c+penalty*shortfall).sum()),2)}

def staffing(p,throughput=45):
    return np.clip(np.ceil(np.maximum(p,0)/throughput),1,30)

def widget(profiles):
    return '''<section><h2>Try a representative day</h2><p>Use the average hourly model estimates from the historical holdout as an illustrative case. No changing price or staffing effect on demand is fitted.</p>
<label>Day <select id="day"><option value="working">Working day</option><option value="nonworking">Non-working day</option></select></label><br>
<label>Fixed hourly staff <input id="staff" type="range" min="1" max="25" value="5"><output id="staffLabel"></output></label><br>
<label>Trips staff can handle/hour <input id="through" type="number" min="1" max="500" value="45"></label><br>
<label>Cost per staff-hour <input id="cost" type="number" min="0" max="1000" value="15"></label><br>
<label>Cost per unserved trip <input id="loss" type="number" min="0" max="1000" value="2"></label>
<pre id="summary" aria-live="polite"></pre>
</section><script>const profiles='''+json.dumps(profiles)+''';
const get=id=>document.getElementById(id);
function render(){
  const input=(id,min,max)=>Math.min(max,Math.max(min,Number(get(id).value)));
  const d=profiles[get("day").value];
  const staff=input("staff",1,25), throughput=input("through",1,500), wage=input("cost",0,1000), penalty=input("loss",0,1000);
  get("staffLabel").textContent=staff;
  function compare(schedule){
    const hours=schedule.reduce((a,b)=>a+b,0);
    const missed=d.reduce((s,v,i)=>s+Math.max(0,v-schedule[i]*throughput),0);
    return hours+" staff-hours | "+Math.round(missed)+" unserved proxy | cost "+(hours*wage+missed*penalty).toFixed(2);
  }
  const fixed=d.map(()=>staff), adaptive=d.map(v=>Math.min(30,Math.max(1,Math.ceil(v / throughput))));
  get("summary").textContent="Fixed staffing: "+compare(fixed)+"\\nModel-based staffing: "+compare(adaptive)+"\\nModel-based schedule (00:00 to 23:00): "+adaptive.join(", ");
}
["day","staff","through","cost","loss"].forEach(id=>get(id).addEventListener("input",render));render();</script>'''

def main(dir):
    path=fetch(dir,URL); x=features(csv_from_zip(path,"hour.csv"))
    assert not x.date.duplicated().any()
    train=x[x.date<"2012-07-01"].copy();test=x[x.date>="2012-07-01"].copy()
    learner=HistGradientBoostingRegressor(loss="poisson",max_iter=160,max_leaf_nodes=25,random_state=30).fit(train[FEATURES],train.cnt)
    season=train.groupby(["workingday","hr"]).cnt.median()
    pred=learner.predict(test[FEATURES]);base=test.join(season.rename("seasonal"),on=["workingday","hr"]).seasonal
    profiles={}
    for k,name in [(1,"working"),(0,"nonworking")]:
        profiles[name]=test.assign(p=pred).query("workingday == @k").groupby("hr").p.mean().reindex(range(24)).round(2).tolist()
    policies={}
    for wage,penalty in [(15,1),(15,2),(15,5)]:
        policies[f"staff_rate_{wage}_shortfall_penalty_{penalty}"]={
            "fixed_5_staff":evaluate_policy(test.cnt,np.full(len(test),5),wage,penalty),
            "historical_calendar_staffing":evaluate_policy(test.cnt,staffing(base),wage,penalty),
            "model_based_staffing":evaluate_policy(test.cnt,staffing(pred),wage,penalty)}
    report({"decision":"Choose staffing policy after comparing labour and shortfall trade-offs; assumptions are editable.",
       "data_sha256":{path.name:checksum(path)},
       "validation":{"fit_rows":len(train),"test_rows":len(test),"cutoff":"2012-07-01",
                     "historical_calendar_MAE":round(mean_absolute_error(test.cnt,base),2),
                     "gradient_boosting_MAE":round(mean_absolute_error(test.cnt,pred),2),
                    "fixed_capacity_and_staffing_replay":policies}},widget(profiles))

if __name__=="__main__": main(read_args().data_dir)
