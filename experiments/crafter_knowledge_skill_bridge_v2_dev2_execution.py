"""Revised direction history, explicit horizons and publicly observed handoffs."""
from experiments import crafter_knowledge_skill_bridge_v2_execution as old
from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts

p=layouts.p


class Episode(old.ActiveEpisode):
    @classmethod
    def open(cls,row,budget,factory,ground,limit):
        p.require(row['root'] in p.DEV_ROOTS and row['role'] in (*p.ROLES,layouts.SMOKE_ROLE),
                  'development and isolated smoke roles only')
        p.require(type(limit) is int and limit in (12,24),'fixed native episode horizon')
        budget.call(row['role'],'trial',row['scene_id'])
        env=factory(row,row['role'],budget,limit)
        episode=cls(env,ground,budget,row,[],[old.packet(env.public,ground,-1)])
        episode.limit=limit
        return episode


def direction_history(trace,heading):
    if type(heading) is not int or not -1<=heading<=3:
        return 'history_unresolved'
    actions=[row.get('action') for row in trace]
    if any(type(action) is not int or not 0<=action<=6 for action in actions):
        return 'history_unresolved'
    moves=[a for a in actions if a<4]
    if not moves:
        return 'no_directional_action' if heading==-1 else 'history_unresolved'
    return 'inherited_direction' if heading==moves[-1] else 'history_unresolved'


def handoff(row,observations,trace,prefix):
    """Shared support, independent qualification and readback check."""
    snapshot=observations[-1]
    if not old.start_supported(row['slot'],snapshot):
        return False,'public_start_unsupported'
    if row['upstream'] is None:
        return True,'initial_state'
    if not prefix or prefix['slot']!=row['upstream'] or prefix['status']!='success' or prefix['offset']!=0:
        return False,'prefix_incomplete'
    if len(observations)!=len(trace)+1 or not trace or prefix['steps']!=len(trace):
        return False,'history_unresolved'
    item=p.GOALS[prefix['slot']]
    if (snapshot['inventory'][item]<=observations[0]['inventory'][item]
            or trace[-1].get('achievement',{}).get(item,0)<=0):
        return False,'prefix_native_public_evidence_missing'
    code=direction_history(trace,snapshot['heading'])
    if code=='history_unresolved':
        return False,code
    if p.GOALS[row['slot']] in old.CRAFT and old.public.near_table(old.tiles(snapshot)):
        return False,'return_to_table_not_observed'
    return True,code


def transition_result(episode,item,initial,achieved,rejected,executed):
    state=episode.state
    if executed and episode.steps[-1]['done'] and state['inventory']['health']==0:
        return 'life_terminated'
    if rejected:
        return rejected
    if state['inventory'][item]>initial:
        return 'success' if episode.steps[-1]['achievement'][item]>achieved else 'public_native_disagreement'
    if episode.steps[-1]['done']:
        return 'exact_time_limit' if len(episode.steps)==episode.limit else 'early_native_done'
    return None


def travel(episode,slot,actor,reserve,rule=None,*,prefix=False):
    goal='chain' if slot=='chain' else p.GOALS[slot]
    item='stone_pickaxe' if goal=='chain' else goal
    offset=len(episode.steps)
    p.require(type(reserve) is int and 0<reserve<=episode.limit-offset,'remaining episode steps')
    initial=episode.state['inventory'][item]
    achieved=episode.steps[-1]['achievement'][item] if episode.steps else 0
    record=dict(slot=slot,goal=goal,offset=offset,reserve=reserve,weights=actor.sha256,gradient_updates=0)
    status='prefix_timeout' if prefix else 'module_deadline'
    for _ in range(reserve):
        action=actor.act(old.features(episode.state,goal))
        before=len(episode.steps)
        rejected=episode.advance(action,goal,actor.sha256,rule)
        result=transition_result(episode,item,initial,achieved,rejected,len(episode.steps)>before)
        if result:
            status=result
            if rejected and len(episode.steps)==before:
                record['rejected_action']=action
            break
    return dict(record,steps=len(episode.steps)-offset,status=status)


def start_case(row,budget,factory,ground,actors,limit):
    episode=Episode.open(row,budget,factory,ground,limit)
    actor=actors.get(row['upstream'])
    prefix=(travel(episode,row['upstream'],actor,6,prefix=True) if actor is not None else None)
    return episode,prefix


def teacher_action(state):
    observation=old.public.Public(None,state['inventory'])
    target=old.public.reference_goal(observation)
    tiles=old.tiles(state)
    action=old.public.teacher(observation,tiles,'chain',state['heading'])
    if action is not None:
        return action,target,None
    visible=old.visible(state,target)
    return None,target,'visible_target_no_public_route' if visible else 'target_out_of_view_or_undecodable'


def demonstration(episode,goal,*,support_labels):
    start=len(episode.steps)
    item='stone_pickaxe' if goal=='chain' else goal
    initial=episode.state['inventory'][item]
    achieved=episode.steps[-1]['achievement'][item] if episode.steps else 0
    result='exact_time_limit'
    labels=[]
    handoffs=[]
    for _ in range(episode.limit-start):
        state=episode.state
        if goal=='chain':
            action,target,reason=teacher_action(state)
        else:
            target=goal
            action=old.public.teacher(old.public.Public(None,state['inventory']),old.tiles(state),goal,state['heading'])
            reason=('visible_target_no_public_route' if old.visible(state,goal)
                    else 'target_out_of_view_or_undecodable') if action is None else None
        if reason:
            result=reason
            break
        before=len(episode.steps)
        rejected=episode.advance(action,goal,None,None)
        executed=len(episode.steps)>before
        if executed and support_labels:
            labels.append((old.features(state,goal),action))
        if executed and goal=='chain' and state['inventory']['stone']<episode.state['inventory']['stone']:
            _,next_target,reason=teacher_action(episode.state)
            handoffs.append(dict(offset=len(episode.steps),target=next_target,
                visible=old.visible(episode.state,next_target),reason=reason,
                trees=[list(point) for point,mat in sorted(old.tiles(episode.state).items()) if mat=='tree']))
        terminal=transition_result(episode,item,initial,achieved,rejected,executed)
        if terminal:
            result=terminal
            break
    return result,labels if result=='success' else [],handoffs
