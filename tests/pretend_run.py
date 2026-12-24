import asyncio, os, sys, json, time, logging
sys.path.insert(0,''+__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))+'')
os.environ.update(METACULUS_TOKEN='x',GEMINI_API_KEY='x')
import pool, research, bot
from forecasting_tools import BinaryQuestion,NumericQuestion,MultipleChoiceQuestion,MetaculusClient,GeneralLlm
from integrations.keenable_searcher import KeenableSearcher
pool.SECONDS_BETWEEN_CALLS={k:0 for k in pool.SECONDS_BETWEEN_CALLS}
pool.available_models=lambda:set(pool.STRONG+pool.LIGHT)
KeenableSearcher._search=lambda s,q:[{"title":"T "+q,"url":"https://example.com/"+str(len(q)),"description":"snip"}]
research.requests=type('R',(),{'get':staticmethod(lambda *a,**k:(_ for _ in ()).throw(IOError()))})
log=[];n={'b':0}; DEAD=set(sys.argv[1].split(',')) if len(sys.argv)>1 else set()
async def direct(self,prompt):
    from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import MonetaryCostManager
    name=self.model; log.append(name); p=str(prompt)
    if name.split('/')[-1] in DEAD: raise RuntimeError('429')
    if 'web search queries' in p: a='1. news q\n2. value q\n3. history q'
    elif 'TEXT_TO' in p or 'START TEXT' in p:
        t=p.split('START TEXT')[1].split('END TEXT')[0]
        if 'Percentile' in t: a=json.dumps([{"percentile":x/100,"value":v} for x,v in [(10,10),(20,20),(40,40),(60,60),(80,80),(90,90)]])
        elif 'Red:' in t: a=json.dumps({"predicted_options":[{"option_name":"Red","probability":.7},{"option_name":"Blue","probability":.3}]})
        else: a=json.dumps({"prediction_in_decimal":float(t.split('Probability:')[1].split('%')[0])/100})
    elif 'Percentile 10' in p: a='Percentile 10: 10 ... Percentile 90: 90'
    elif 'Red' in p: a='Red: 70\nBlue: 30'
    else: n['b']+=1; a=f'Probability: {[10,20,60][n["b"]%3]}%'
    return type('T',(),{'data':a})()
GeneralLlm._mockable_direct_call_to_model=direct
posts=[]
qs=[BinaryQuestion(question_text='Will X?',id_of_post=1,id_of_question=1,page_url='u',resolution_criteria='see https://a.gov/x.'),
 NumericQuestion(question_text='How many?',id_of_post=2,id_of_question=2,page_url='u',upper_bound=100,lower_bound=0,open_upper_bound=True,open_lower_bound=False),
 MultipleChoiceQuestion(question_text='Colour Red or Blue?',id_of_post=3,id_of_question=3,page_url='u',options=['Red','Blue']),
 BinaryQuestion(question_text='done',id_of_post=4,id_of_question=4,page_url='u',already_forecasted=True)]
C=MetaculusClient
async def gq(s,f,*a,**k):
    return list(qs) if f.allowed_tournaments[0] in (33232,'bot-testing-area') else []
C.get_questions_matching_filter=gq
C._post_question_prediction=lambda s,i,pl:posts.append((i,{k:(v if not isinstance(v,list) else (len(v),v[0],v[-1])) for k,v in pl.items() if v is not None}))
C.post_question_comment=lambda s,*a,**k:posts.append(('comment',a[0],len(a[1]) if len(a)>1 else k.keys()))
print(research.links_in(qs[0]))
if not DEAD: logging.disable(logging.ERROR)
asyncio.run(bot.run('--test' in sys.argv))
for p in posts: print(p)
