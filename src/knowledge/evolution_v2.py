"""Opt-in scoped, replayable Knowledge Evolution with once-per-attempt cost.

The caller owns physical admission/journaling. An already-executed attempt
over budget is a contract violation, never silently relabelled not executed.
Old KnowledgeEvolution and all its serialized records remain unchanged.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal, localcontext
import json

from src.knowledge.evolution import KnowledgeEvolution
from src.knowledge.evidence_v2 import (
    EvidenceAuthorityV2, VerifiedEvidenceV2, VerifiedProbeAttemptV2, KINDS,
    canonical, fingerprint, digest, attempt_header,
)
from src.knowledge.statistics_v2 import (
    AtomicPropositionV2, identifier, number, observation, validate_statistics,
)

VERSION='knowledge_evolution_v2'
STATE_FIELDS=set(('schema_version config scope authorities claims mechanisms lineage propositions '
                  'evidence operations seen_evidence associations independent_worlds attempts '
                  'budget_total budget_remaining budget_remaining_exact version history extension_history').split())


class ExecutedProbeBudgetViolation(ValueError):
    def __init__(self,summary):
        super().__init__('executed probe exceeds admitted budget; preserve external failed-run journal')
        self.summary=summary


class KnowledgeEvolutionV2(KnowledgeEvolution):
    def __init__(self,config,*,scope,authorities):
        fields={'n_min','alpha_0','beta_0','confidence','tau_confirm','tau_reject',
                'interval_method','budget','budget_unit'}
        if type(config) is not dict or set(config)!=fields:
            raise ValueError('complete explicit v2 configuration required')
        validate_statistics({k:v for k,v in config.items() if k not in {'budget','budget_unit'}})
        number(config['budget'],'budget');identifier(config['budget_unit'],'budget unit')
        self.config=deepcopy(config)
        self._scope=canonical(scope)
        self._authorities={}
        for authority in authorities:
            if not isinstance(authority,EvidenceAuthorityV2):
                raise ValueError('trusted v2 authorities required')
            source=authority.source
            if source['producer'] in self._authorities or canonical(source['scope'])!=self._scope:
                raise ValueError('duplicate authority or cross-scope authority')
            self._authorities[source['producer']]=authority
        if not self._authorities:raise ValueError('at least one registered source required')
        self.propositions,self.mechanisms,self.evidence={},{},[]
        self.claims,self.lineage={},{}
        self._seen,self._associations,self._world_seen={},{},{}
        self._attempts={}
        self.operations,self.history=[],[]
        self.extension_history=[]
        self.version=0

    @property
    def budget_remaining(self):
        return float(self._remaining_decimal())

    def _remaining_decimal(self):
        # Independent of ambient Decimal precision; sufficient for all finite
        # float64 decimal exponents and exact bounded integer operation counts.
        with localcontext() as context:
            context.prec=800
            total=Decimal(str(self.config['budget']))
            spent=sum((Decimal(str(x['cost'])) for x in self._attempts.values()),Decimal(0))
            return total-spent

    def can_admit_probe(self,estimated_cost):
        number(estimated_cost,'estimated probe cost')
        return Decimal(str(estimated_cost))<=self._remaining_decimal()

    def _event(self,kind,**fields):
        self.version+=1
        self.history.append(dict(version=self.version,event=kind,**fields))

    def register_claim(self,proposition_id,*,kind,target_id,mechanism_context_sha256,subject=None):
        identifier(proposition_id,'proposition id')
        if proposition_id in self.claims or type(kind) is not str or kind not in KINDS:
            raise ValueError('new typed atomic claim required')
        if kind=='reachability':
            if subject is not None:raise ValueError('reachability has no ablated subject')
        else:identifier(subject,'claim subject')
        identifier(target_id,'target capability')
        digest(mechanism_context_sha256,'mechanism statement context')
        self.claims[proposition_id]=dict(kind=kind,subject=subject,target_id=target_id,
                                       mechanism_context_sha256=mechanism_context_sha256)
        self.propositions[proposition_id]=AtomicPropositionV2(
            proposition_id,alpha_0=self.config['alpha_0'],beta_0=self.config['beta_0'])
        self.operations.append(dict(event='claim',id=proposition_id,**self.claims[proposition_id]))
        self._event('claim',id=proposition_id)

    def register_mechanism(self,mechanism_id,proposition_ids,*,derived_from=None):
        identifier(mechanism_id,'mechanism id')
        if (mechanism_id in self.mechanisms or type(proposition_ids) not in (list,tuple)
                or not proposition_ids or len(set(proposition_ids))!=len(proposition_ids)
                or any(x not in self.claims for x in proposition_ids)):
            raise ValueError('new mechanism and complete distinct registered claims required')
        if derived_from is not None and derived_from not in self.mechanisms:
            raise ValueError('derived relation requires existing parent')
        if len({(self.claims[x]['target_id'],self.claims[x]['mechanism_context_sha256'])
                for x in proposition_ids})!=1:
            raise ValueError('required claims must bind the same target and mechanism statement')
        used={x for group in self.mechanisms.values() for x in group}
        if any(x in used or self.propositions[x].support or self.propositions[x].counterevidence
               or self.propositions[x].status!='candidate' for x in proposition_ids):
            raise ValueError('new relation needs new candidate claims; no inherited confirmation')
        self.mechanisms[mechanism_id]=tuple(proposition_ids)
        self.lineage[mechanism_id]=dict(derived_from=derived_from,lifecycle='current')
        self.operations.append(dict(event='mechanism',id=mechanism_id,
                                    claims=list(proposition_ids),derived_from=derived_from))
        self._event('mechanism',id=mechanism_id,derived_from=derived_from)
        return self.assess_mechanism(mechanism_id)

    def assess_mechanism(self,mechanism_id):
        ids=self.mechanisms[mechanism_id]
        states={key:self.propositions[key].status for key in ids}
        status=('confirmed' if all(s=='confirmed' for s in states.values()) else
                'candidate' if all(s=='candidate' for s in states.values()) else 'testing')
        return dict(mechanism_id=mechanism_id,status=status,claims=states,
                    scope=json.loads(self._scope),
                    lineage=dict(self.lineage[mechanism_id]))

    def confirmed_mechanism_ids(self):
        return tuple(key for key in sorted(self.mechanisms)
                     if self.lineage[key]['lifecycle']=='current'
                     and self.assess_mechanism(key)['status']=='confirmed')

    def _assessment(self,proposition_id,**extra):
        result=self.propositions[proposition_id].interval(self.config['confidence'])
        result['mechanisms']=[self.assess_mechanism(key) for key,claims in self.mechanisms.items()
                              if proposition_id in claims]
        return dict(result,**extra)

    def _charge_attempt(self,header):
        key=(header['producer'],header['source_version'],header['attempt_id'])
        encoded=fingerprint(header)
        if key in self._attempts:
            if self._attempts[key]['fingerprint']!=encoded:
                raise ValueError('physical attempt identity changed')
            return 0.,False
        if not self.can_admit_probe(header['cost']):
            raise ExecutedProbeBudgetViolation(dict(
                budget_exhausted=True,actual_executed_cost=header['cost'],
                budget_remaining=self.budget_remaining))
        number(header['cost'],'actual attempt cost')
        cost=header['cost']
        self._attempts[key]=dict(fingerprint=encoded,cost=cost)
        return cost,True

    def record_attempt(self,attempt):
        if not isinstance(attempt,VerifiedProbeAttemptV2):
            raise PermissionError('trusted physical attempt required independently of evidence')
        raw=attempt.to_dict()
        if raw['producer'] not in self._authorities:raise PermissionError('unknown attempt source')
        raw=self._authorities[raw['producer']].validate_attempt(attempt)
        if not raw['executed']:
            return dict(not_executed=True,admitted=self.can_admit_probe(raw['cost']),charged_cost=0.)
        charged,fresh=self._charge_attempt(raw)
        if fresh:
            self.operations.append(dict(event='attempt',receipt=raw))
            self._event('attempt',attempt_id=raw['attempt_id'],charged_cost=charged)
        return dict(charged_cost=charged,duplicate=not fresh,budget_remaining=self.budget_remaining)

    def record(self,proposition_id,value,evidence):
        value=observation(value)
        if proposition_id not in self.claims:raise KeyError(proposition_id)
        if not isinstance(evidence,VerifiedEvidenceV2):
            raise PermissionError('raw or legacy evidence requires explicit trusted v2 conversion')
        payload=evidence.to_dict()
        source=payload['intervention_metadata']['producer']
        if source not in self._authorities:raise PermissionError('unregistered producer')
        authority=self._authorities[source]
        payload,_=authority.validate(evidence)
        expected=authority.observation(evidence,self.claims[proposition_id])
        if type(value) is not type(expected) or value!=expected:
            raise ValueError('caller observation conflicts with claim-specific verified outcome')
        meta=payload['intervention_metadata']
        identity=(source,meta['source_version'],meta['evidence_id'])
        sample=(proposition_id,meta['base_world_id'])
        association=(proposition_id,*identity)
        encoded=fingerprint(payload)
        if identity in self._seen and self._seen[identity]!=encoded:
            raise ValueError('stable evidence identity changed content or outcome')
        if association in self._associations:
            return self._assessment(proposition_id,duplicate=True,charged_cost=0.)
        if not meta['executed']:
            return self._assessment(proposition_id,not_executed=True,
                                    budget_exhausted=not self.can_admit_probe(meta['cost']),
                                    charged_cost=0.)
        try:
            charged,_=self._charge_attempt(attempt_header(payload))
        except ExecutedProbeBudgetViolation as exc:
            exc.summary.update(self._assessment(proposition_id))
            raise
        counted=type(value) is int and sample not in self._world_seen
        prior=self.propositions[proposition_id].status
        if counted:
            self.propositions[proposition_id].update(
                value,self.config['n_min'],self.config['tau_confirm'],
                self.config['tau_reject'],self.config['confidence'])
            self._world_seen[sample]=value
        self._seen[identity]=encoded
        self._associations[association]=value
        self.evidence.append(dict(proposition_id=proposition_id,observation=value,
                                  evidence=payload,counted=counted))
        self.operations.append(dict(event='record',id=proposition_id,
                                    observation=value,evidence=payload))
        self._event('record',id=proposition_id,evidence_id=meta['evidence_id'],
                    prior_status=prior,status=self.propositions[proposition_id].status,
                    counted=counted,charged_cost=charged)
        return self._assessment(
            proposition_id,counted=counted,duplicate_independent_world=(
                type(value) is int and not counted),charged_cost=charged)

    def append_extension_history(self,event):
        # Upper-layer lineage slot: opaque raw state/observations are not accepted.
        fields={'event_id','kind','parent_id','child_id'}
        if type(event) is not dict or set(event)!=fields:
            raise ValueError('versioned lineage extension fields required')
        for key in fields:identifier(event[key],key)
        if (event['kind'] not in {'refine','merge','retire','supersede'}
                or event['parent_id'] not in self.mechanisms
                or event['child_id'] not in self.mechanisms):
            raise ValueError('registered Knowledge lineage only')
        if any(x['event_id']==event['event_id'] for x in self.extension_history):
            raise ValueError('duplicate lineage event')
        self.extension_history.append(deepcopy(event))
        self.operations.append(dict(event='extension',value=deepcopy(event)))
        self._event('extension',event_id=event['event_id'])

    def to_dict(self):
        return dict(
            schema_version=VERSION,config=deepcopy(self.config),scope=json.loads(self._scope),
            authorities={key:dict(source=value.source,schema=value.schema.to_dict(),
                                  interfaces=value.interfaces())
                         for key,value in sorted(self._authorities.items())},
            claims=deepcopy(self.claims),mechanisms={k:list(v) for k,v in self.mechanisms.items()},
            lineage=deepcopy(self.lineage),propositions={k:asdict(v) for k,v in self.propositions.items()},
            evidence=deepcopy(self.evidence),operations=deepcopy(self.operations),
            seen_evidence=[dict(key=list(k),fingerprint=v) for k,v in sorted(self._seen.items())],
            associations=[dict(key=list(k),observation=v) for k,v in sorted(self._associations.items())],
            independent_worlds=[dict(key=list(k),observation=v) for k,v in sorted(self._world_seen.items())],
            attempts=[dict(key=list(k),**v) for k,v in sorted(self._attempts.items())],
            budget_total=self.config['budget'],budget_remaining=self.budget_remaining,
            budget_remaining_exact=str(self._remaining_decimal()),
            version=self.version,history=deepcopy(self.history),
            extension_history=deepcopy(self.extension_history))

    @classmethod
    def from_dict(cls,value,*,authorities):
        if (type(value) is not dict or set(value)!=STATE_FIELDS
                or value.get('schema_version')!=VERSION):
            raise ValueError('explicit v2 snapshot required; no legacy/partial restore')
        result=cls(value['config'],scope=value['scope'],authorities=authorities)
        expected=result.to_dict()
        if set(value)!=set(expected) or value['authorities']!=expected['authorities']:
            raise ValueError('snapshot schema, source or public layout changed')
        if type(value['operations']) is not list:raise ValueError('ordered operation journal required')
        for op in value['operations']:
            if type(op) is not dict:raise ValueError('operation must be JSON mapping')
            if op.get('event')=='claim' and set(op)=={'event','id','kind','subject','target_id','mechanism_context_sha256'}:
                result.register_claim(op['id'],kind=op['kind'],subject=op['subject'],
                                      target_id=op['target_id'],
                                      mechanism_context_sha256=op['mechanism_context_sha256'])
            elif op.get('event')=='mechanism' and set(op)=={'event','id','claims','derived_from'}:
                result.register_mechanism(op['id'],op['claims'],derived_from=op['derived_from'])
            elif op.get('event')=='record' and set(op)=={'event','id','observation','evidence'}:
                producer=op['evidence']['intervention_metadata']['producer']
                if producer not in result._authorities:raise PermissionError('snapshot source unknown')
                verified=result._authorities[producer].certify(op['evidence'])
                result.record(op['id'],op['observation'],verified)
            elif op.get('event')=='attempt' and set(op)=={'event','receipt'}:
                producer=op['receipt']['producer']
                if producer not in result._authorities:raise PermissionError('attempt source unknown')
                result.record_attempt(result._authorities[producer].certify_attempt(op['receipt']))
            elif op.get('event')=='extension' and set(op)=={'event','value'}:
                result.append_extension_history(op['value'])
            else:raise ValueError('unknown operation or extra operation fields')
        if canonical(result.to_dict())!=canonical(value):
            raise ValueError('snapshot counts, budget, lineage or state inconsistent with verified journal')
        return result
