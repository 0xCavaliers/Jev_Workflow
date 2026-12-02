import unittest
from pathlib import Path
from unittest.mock import patch
from skillopt.envs.alfworld_jev_ctrl import controller as c
from tests.test_alfworld_jev_ctrl import PROMPT, META, USAGE

class Client:
    def __init__(self): self.calls=[]
    def decide(self, **kwargs):
        self.calls.append(kwargs)
        key=next(iter(kwargs['questions']))
        choice='none' if key=='pickup_action' else 'go_to_cabinet_2'
        return {'answers':{key:{'choice':choice}},'usage':{'input_tokens':10,'output_tokens':2}}

class ComboTests(unittest.TestCase):
    def test_pickup_none_routes_search_once_and_counts_both(self):
        client=Client(); policy=c.JevDecisionPolicy(client,points=[6,7],max_completion_tokens=100)
        with patch.object(c,'chat_target',return_value=('<action>go to cabinet 1</action>',USAGE)):
            out,record,delta=policy(PROMPT,'<pickup_request/>',META,[])
        self.assertIn('<action>go to cabinet 2</action>',out)
        self.assertEqual(len(client.calls),2)
        self.assertEqual(record['previous_controller']['point'],7)
        self.assertEqual(record['point'],6)
        self.assertEqual(delta['jev_calls'],2)
        stats=policy.episode_stats([{'controller':record}])
        self.assertEqual(stats['pickup_requests'],1)
        self.assertEqual(stats['search_requests'],1)

    def test_search_guidance_identical_to_historical_point6(self):
        root=Path(__file__).resolve().parents[1]/'ckpt/alfworld_jev_ctrl'
        _,expected=c.split_search_guidance((root/'gpt5.5_skill_search6_v2.md').read_text())
        for combo,kind in [('combo6_2','HOLD'),('combo6_7','PICKUP')]:
            model,actual=c.split_search_guidance((root/f'gpt5.5_skill_{combo}.md').read_text())
            self.assertEqual(actual,expected)
            model,other=c.split_guidance(model,kind)
            self.assertTrue(other)
            self.assertNotIn('JEV_',model)
