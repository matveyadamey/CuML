import unittest
import numpy as np
import pandas as pd
from .scheduler import Scheduler, Action
from .metrics import ProfitMetric, TradingPolicy
from .validation import Validation, ModelHooks

class TestPipeline(unittest.TestCase):
    def test_profit(self):
        m=ProfitMetric(TradingPolicy(max_shares=10,threshold=.6,sizing='fixed'))
        for p,start,end in [(.8,100,103),(.2,100,98),(.5,100,90),(.8,100,99)]:
            m.settle(dict(entry_price=start,p_up=p,quantity=m.policy.position(p),generation=1,revision=0),end,None)
        self.assertEqual(m.summary()['cumulative_profit'],40)
        self.assertAlmostEqual(m.summary()['cem'],40/3)
        self.assertEqual(m.summary()['n_trades'],3)
        self.assertEqual(m.summary()['n_signals'],4)
    def test_confidence_and_cost(self):
        policy=TradingPolicy(threshold=.6,max_shares=100,commission_bps=10)
        self.assertAlmostEqual(policy.position(.6),20)
        self.assertAlmostEqual(policy.position(.4),-20)
        self.assertEqual(policy.position(.55),0)
        self.assertEqual(TradingPolicy(allow_short=False).position(.2),0)
        m=ProfitMetric(policy)
        r=m.settle(dict(entry_price=100,p_up=.6,quantity=20,generation=1,revision=0),101,None)
        self.assertAlmostEqual(r['profit'],15.98)
    def test_calendar(self):
        s=Scheduler()
        t=pd.Timestamp('2025-01-31',tz='UTC'); s.commit(Action.PRETRAIN,t)
        self.assertEqual(s.due(t+pd.Timedelta(minutes=5)),Action.NONE)
        self.assertEqual(s.due(t+pd.Timedelta(hours=1)),Action.UPDATE)
        self.assertEqual(s.due(pd.Timestamp('2025-03-31',tz='UTC')),Action.PRETRAIN)
    def test_replay_no_future_and_versions(self):
        calls=[]
        def fit(X,y,w):
            calls.append(('fit',X.copy(),y.copy())); return .8
        def upd(model,X,y,w):
            calls.append(('update',X.copy(),y.copy())); return model
        def pred(model,X): return np.repeat(model,len(X))
        def frame(times,prices,ids,ticker='A'):
            return pd.DataFrame(dict(timestamp=times,ticker=ticker,price=prices,f=ids))
        history=frame(['2025-01-29','2025-01-30','2025-01-31'],[100,101,99],[0,1,2])
        v=Validation(ModelHooks(fit,pred,upd),['f'],metric=ProfitMetric(TradingPolicy(sizing='fixed',max_shares=1)))
        v.bootstrap(history)
        self.assertEqual(calls[-1][1].f.tolist(),[0,1])
        f=v.inference(frame(['2025-02-01'],[100],[3]))
        self.assertEqual(calls[-1][1].f.tolist(),[0,1,2])
        self.assertEqual(v.report()['overall']['n_signals'],0)
        v.inference(frame(['2025-03-31'],[101],[4]))
        self.assertEqual(v.report()['overall']['n_signals'],1)
        self.assertEqual(v.metric.records[-1]['generation'],int(f.generation.iloc[0]))
        v.inference(frame(['2025-04-01'],[98],[5]))
        self.assertEqual(v.generation,2)
        self.assertEqual(v.report()['current_generation']['n_signals'],0)
        self.assertEqual(v.report()['overall']['n_signals'],2)
        self.assertNotIn(5,calls[-1][1].f.tolist())
        with self.assertRaises(ValueError): v.inference(frame(['2025-04-01'],[100],[6]))
    def test_ticker_isolation(self):
        def fit(X,y,w): return .9
        def pred(m,X): return np.repeat(m,len(X))
        def df(t,pa,pb):
            return pd.DataFrame({'timestamp':[t,t],'ticker':['A','B'],'price':[pa,pb]})
        hist=pd.concat([df('2025-01-01',100,200),df('2025-01-02',101,199)])
        v=Validation(ModelHooks(fit,pred),['price'],metric=ProfitMetric(TradingPolicy(max_shares=1,sizing='fixed'))).bootstrap(hist)
        v.inference(df('2025-01-03',100,200)); v.inference(df('2025-01-04',102,197))
        self.assertEqual({r['ticker']:r['profit'] for r in v.metric.records},{'A':2,'B':-3})
        self.assertEqual(v.report()['pending_forecasts'],2)
    def test_replay_equals_live(self):
        def fit(X,y,w): return .8
        def pred(m,X): return np.repeat(m,len(X))
        df=pd.DataFrame({'timestamp':pd.date_range('2025-01-01',periods=8,freq='h'),'ticker':'A','price':[100,101,99,102,101,104,103,102]})
        a=Validation(ModelHooks(fit,pred),['price'],run_id='replay').bootstrap(df.iloc[:3])
        b=Validation(ModelHooks(fit,pred),['price'],run_id='replay').bootstrap(df.iloc[:3])
        a.run(df.iloc[3:])
        for _,batch in df.iloc[3:].groupby('timestamp'): b.inference(batch)
        self.assertEqual(a.report(),b.report())
        pd.testing.assert_frame_equal(a.metric.frame(),b.metric.frame())

if __name__=='__main__': unittest.main()
