import asyncio,json
import httpx
from skydiscover.config import Config,LLMModelConfig
from skydiscover.context_builder.default.builder import DefaultContextBuilder
from skydiscover.llm.openai import OpenAILLM
from skydiscover.search.base_database import Program

def test_task_only_first_prompt_and_later_rubric_context():
 messages=[{'role':'user','content':'original question'},{'role':'assistant','content':'prior answer'},{'role':'user','content':'followup'}]
 c=Config.from_dict({'language':'text','prompt':{'task_messages':messages,'first_answer_task_only':True,'user_template':'full_answer_user_message','system_message':'rewrite instruction'}})
 b=DefaultContextBuilder(c);b.set_system_context('rubric','RUBRIC_SENTINEL')
 first=b.build_prompt(None,{})
 assert first['system'] is None and first['messages']==messages
 later=b.build_prompt(Program(id='p',solution='candidate',language='text',metrics={'combined_score':.5}),{})
 assert 'RUBRIC_SENTINEL' in later['system'] and later['messages'][:3]==messages
 assert Config.from_dict(c.to_dict()).context_builder.first_answer_task_only

def test_none_system_omits_only_the_extra_system_message():
 seen=[]
 def respond(request):
  seen.append(json.loads(request.content));return httpx.Response(200,json={'id':'fixture','object':'chat.completion','created':1,'model':'fixture','choices':[{'index':0,'message':{'role':'assistant','content':'answer'},'finish_reason':'stop'}]})
 m=OpenAILLM(LLMModelConfig(name='fixture',api_base='https://example.invalid',api_key='fixture',max_tokens=10,retries=0,single_request=True))
 m.client._client.close();m.client._client=httpx.Client(transport=httpx.MockTransport(respond))
 messages=[{'role':'user','content':'original'}]
 asyncio.run(m.generate(None,messages));asyncio.run(m.generate('system',messages))
 assert seen[0]['messages']==messages
 assert seen[1]['messages']==[{'role':'system','content':'system'}]+messages
 m.client.close()
