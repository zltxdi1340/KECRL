"""Opt-in public evidence schema and trusted-receipt admission.

The authority's resolver must be supplied by a bound, trusted adapter/manifest
reader, never by the Agent per record. Checksums alone do not prove legality.
This is a research access contract, not an OS or cryptographic sandbox.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from src.knowledge.contracts import KnowledgeEvidence
from src.knowledge.statistics_v2 import count, identifier, number, observation

VERSION = 'knowledge_evidence_v2'
ROLES = {'development', 'acquisition', 'confirmation', 'final_downstream'}
KINDS = {'reachability', 'necessity', 'start_role', 'hold_role', 'cost'}


def canonical(value):
    def validate(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float:
            number(item, 'JSON number')
        elif type(item) is list:
            for child in item:validate(child)
        elif type(item) is dict and all(type(k) is str for k in item):
            for child in item.values():validate(child)
        else:
            raise ValueError('finite ordinary JSON values only')
    validate(value)
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest(value, name):
    if (type(value) is not str or len(value)!=64
            or any(c not in '0123456789abcdef' for c in value)):
        raise ValueError(f'{name} must be a lowercase SHA256 identifier')
    return value


def public_key(key):
    identifier(key,'public field')
    low=key.lower()
    forbidden=('semantic','oracle','recipe','policy','gradient','trajectory','coordinate',
               'position','native_handle','module_performance','skill_success_rate')
    if (any(part in low for part in forbidden) or low in {'world','_world','_player','qpos','qvel','x','y','z','handle'}
            or low.endswith(('_pos','_xyz','_coords','_x','_y','_z'))):
        raise ValueError('private/skill-side field forbidden in public evidence')


def public_tree(value):
    if type(value) is dict:
        for key,child in value.items():
            public_key(key);public_tree(child)
    elif type(value) is list:
        for child in value:public_tree(child)
    else:canonical(value)


class PublicEvidenceSchemaV2:
    def __init__(self, layouts):
        fields={'before_state','after_state','public_observation'}
        if type(layouts) is not dict or set(layouts)!=fields:
            raise ValueError('explicit three public field layouts required')
        def check(shape):
            if type(shape) is dict:
                for key,child in shape.items():public_key(key);check(child)
            elif shape not in ('count','flag','sha256'):
                raise ValueError('public leaf types are count,flag,sha256 only')
        for shape in layouts.values():
            if type(shape) is not dict:raise ValueError('public mapping layout required')
            check(shape)
        self._layouts=canonical(layouts)

    def to_dict(self):
        return json.loads(self._layouts)

    def validate(self,payload):
        def walk(value,shape):
            if value is None:return False
            if type(shape) is dict:
                if type(value) is not dict or set(value)-set(shape):
                    raise ValueError('unknown public state field or non-JSON container')
                complete=True
                for key,child in shape.items():
                    if key not in value:complete=False
                    else:complete=walk(value[key],child) and complete
                return complete
            if shape=='count':count(value,'public count')
            elif shape=='flag':
                if type(value) is not bool:raise ValueError('public flag must be strict bool')
            else:digest(value,'public digest')
            return True
        complete=True
        for key,shape in self.to_dict().items():
            complete=walk(payload[key],shape) and complete
        return complete


@dataclass(frozen=True)
class EvidenceSourceV2:
    producer: str
    source_version: str
    role: str
    admissible_for_confirmation: bool
    scope: dict
    manifest_sha256: str
    verifier_sha256: str

    def __post_init__(self):
        identifier(self.producer,'producer');identifier(self.source_version,'source_version')
        if (type(self.role) is not str or self.role not in ROLES or type(self.admissible_for_confirmation) is not bool
                or (self.role in {'development','final_downstream'} and self.admissible_for_confirmation)):
            raise ValueError('role and confirmation permission conflict')
        if type(self.scope) is not dict or not self.scope:
            raise ValueError('nonempty frozen scope required')
        public_tree(self.scope)
        count(self.scope.get('window_steps'),'scope window',positive=True)
        digest(self.manifest_sha256,'source manifest');digest(self.verifier_sha256,'trusted verifier')


@dataclass(frozen=True)
class VerifiedEvidenceV2:
    canonical_payload: str
    issuer: object

    def to_dict(self):
        return json.loads(self.canonical_payload)


@dataclass(frozen=True)
class VerifiedProbeAttemptV2:
    canonical_payload: str
    issuer: object

    def to_dict(self):
        return json.loads(self.canonical_payload)


def attempt_header(payload):
    meta=payload['intervention_metadata']
    value={k:meta[k] for k in ['producer','source_version','attempt_id','pair_id',
                              'base_world_id','role','executed','cost']}
    return dict(value,scope=payload['environment_scope'])


class EvidenceAuthorityV2:
    """Compare to independently retrieved, trusted evidence; no caller self-certification."""
    def __init__(self,source,schema,resolver,*,claim_verifier=None,attempt_resolver=None):
        if (not isinstance(source,EvidenceSourceV2) or not isinstance(schema,PublicEvidenceSchemaV2)
                or not callable(resolver) or (claim_verifier is not None and not callable(claim_verifier))
                or (attempt_resolver is not None and not callable(attempt_resolver))):
            raise ValueError('registered source/schema/trusted resolver required')
        self._source=canonical(asdict(source))
        self.schema=schema
        self._resolver,self._claim_verifier=resolver,claim_verifier
        self._attempt_resolver=attempt_resolver
        self._issuer=object()

    @property
    def source(self):
        return json.loads(self._source)

    def interfaces(self):
        return dict(claim_verifier=self._claim_verifier is not None,
                    attempt_resolver=self._attempt_resolver is not None)

    def _validate_attempt(self,value):
        fields={'producer','source_version','attempt_id','pair_id','base_world_id',
                'role','scope','executed','cost'}
        if type(value) is not dict or set(value)!=fields:
            raise ValueError('exact physical attempt receipt required')
        source=self.source
        if source['role']=='final_downstream' or value['role']=='final_downstream':
            raise PermissionError('final downstream attempts do not enter Knowledge budget')
        for key in ['producer','source_version','role']:
            if type(value[key]) is not str or value[key]!=source[key]:
                raise PermissionError('physical attempt source or role differs')
        for key in ['attempt_id','pair_id','base_world_id']:identifier(value[key],key)
        if canonical(value['scope'])!=canonical(source['scope']):
            raise PermissionError('physical attempt scope differs')
        if type(value['executed']) is not bool:raise ValueError('strict executed flag required')
        number(value['cost'],'physical attempt cost')

    def certify_attempt(self,value):
        self._validate_attempt(value)
        if self._attempt_resolver is None:
            raise PermissionError('independent trusted physical-attempt resolver required')
        expected=self._attempt_resolver(value['attempt_id'])
        self._validate_attempt(expected)
        if canonical(expected)!=canonical(value):
            raise PermissionError('physical cost receipt differs from trusted journal')
        return VerifiedProbeAttemptV2(canonical(value),self._issuer)

    def validate_attempt(self,value):
        if not isinstance(value,VerifiedProbeAttemptV2) or value.issuer is not self._issuer:
            raise PermissionError('unissued physical attempt')
        payload=value.to_dict();self._validate_attempt(payload)
        return payload

    def _validate(self,payload):
        if type(payload) is not dict or set(payload)!=set(KnowledgeEvidence.__dataclass_fields__):
            raise ValueError('exact KnowledgeEvidence public envelope required')
        meta=payload['intervention_metadata']
        fields={'schema_version','producer','source_version','evidence_id','attempt_id',
                'pair_id','base_world_id','role','admissible_for_confirmation','executed',
                'cost','outcome','control_outcome','window_steps','intervention','guarantee',
                'target_id','mechanism_context_sha256'}
        if type(meta) is not dict or set(meta)!=fields or meta['schema_version']!=VERSION:
            raise ValueError('exact versioned evidence metadata required')
        source=self.source
        if source['role']=='final_downstream' or meta['role']=='final_downstream':
            raise PermissionError('final downstream evidence cannot enter Knowledge updates')
        for key in ['producer','source_version','role','admissible_for_confirmation']:
            if type(meta[key]) is not type(source[key]) or meta[key]!=source[key]:
                raise PermissionError('producer/role/permission differs from trusted source')
        if canonical(payload['environment_scope'])!=canonical(source['scope']):
            raise PermissionError('evidence scope differs; no cross-scope pooling')
        for key in ['evidence_id','attempt_id','pair_id','base_world_id']:identifier(meta[key],key)
        identifier(meta['target_id'],'target capability')
        digest(meta['mechanism_context_sha256'],'mechanism statement context')
        if type(meta['executed']) is not bool:raise ValueError('strict executed flag required')
        number(meta['cost'],'attempt cost')
        count(meta['window_steps'],'window',positive=True)
        if meta['window_steps']!=source['scope']['window_steps']:raise ValueError('scope window differs')
        if (type(payload['evidence_validity']) is not str
                or payload['evidence_validity'] not in {'valid','invalid','confounded','unknown'}):
            raise ValueError('validity and outcome are separate enums')
        if any(type(meta[k]) is not str or meta[k] not in {'FOUND','PROVEN_UNREACHABLE','UNKNOWN'}
               for k in ['outcome','control_outcome']):
            raise ValueError('unknown reference outcome')
        intervention=meta['intervention']
        if type(intervention) is not dict or set(intervention)!={'kind','subject','assignment','temporal_role'}:
            raise ValueError('exact intervention declaration required')
        if intervention['kind']=='none':
            if any(intervention[k] is not None for k in ['subject','assignment','temporal_role']):
                raise ValueError('non-intervention contains an assignment')
        elif intervention['kind']=='ablation':
            identifier(intervention['subject'],'intervention subject')
            if type(intervention['assignment']) is not int or intervention['assignment']!=0:
                raise ValueError('necessity ablation requires strict zero assignment')
            if intervention['temporal_role']!='whole_window':
                raise ValueError('necessity evidence requires assignment throughout the window')
        else:raise ValueError('unsupported intervention kind')
        guarantee=meta['guarantee']
        if type(guarantee) is not dict or set(guarantee)!={'kind','window_steps','receipt_sha256','control_receipt_sha256'}:
            raise ValueError('exact proof guarantee required')
        if (type(guarantee['kind']) is not str
                or guarantee['kind'] not in {'none','witness','exhaustive_finite','temporal_contrast','bounded_cost'}):
            raise ValueError('unsupported proof kind')
        if type(guarantee['window_steps']) is not int or guarantee['window_steps']!=meta['window_steps']:
            raise ValueError('proof window differs')
        for key in ['receipt_sha256','control_receipt_sha256']:
            if guarantee[key] is not None:digest(guarantee[key],key)
        public_tree(payload['environment_scope'])
        return self.schema.validate(payload)

    def certify(self,evidence):
        payload=({key:getattr(evidence,key) for key in KnowledgeEvidence.__dataclass_fields__}
                 if isinstance(evidence,KnowledgeEvidence) else evidence)
        self._validate(payload)
        # The resolver belongs to the verified adapter/manifest, not the Agent.
        trusted=self._resolver(payload['intervention_metadata']['evidence_id'])
        trusted=({key:getattr(trusted,key) for key in KnowledgeEvidence.__dataclass_fields__}
                 if isinstance(trusted,KnowledgeEvidence) else trusted)
        self._validate(trusted)
        if canonical(payload)!=canonical(trusted):
            raise PermissionError('evidence differs from trusted receipt; booleans/checksums are insufficient')
        if self._attempt_resolver is not None:
            self.certify_attempt(attempt_header(payload))
        return VerifiedEvidenceV2(canonical(payload),self._issuer)

    def validate(self,evidence):
        if not isinstance(evidence,VerifiedEvidenceV2) or evidence.issuer is not self._issuer:
            raise PermissionError('unissued or foreign evidence receipt')
        payload=evidence.to_dict()
        complete=self._validate(payload)
        return payload,complete

    def observation(self,evidence,claim):
        payload,complete=self.validate(evidence)
        meta=payload['intervention_metadata'];guarantee=meta['guarantee']
        if (meta['target_id']!=claim['target_id']
                or meta['mechanism_context_sha256']!=claim['mechanism_context_sha256']):
            return 'bottom'
        if (not complete or payload['evidence_validity']!='valid' or not meta['executed']
                or not meta['admissible_for_confirmation']):
            return 'bottom'
        kind=claim['kind'];intervention=meta['intervention']
        if kind=='reachability':
            if intervention['kind']=='ablation':
                return 1 if meta['control_outcome']=='FOUND' and guarantee['control_receipt_sha256'] else 'bottom'
            if not guarantee['receipt_sha256']:return 'bottom'
            if meta['outcome']=='FOUND' and guarantee['kind']=='witness':return 1
            if meta['outcome']=='PROVEN_UNREACHABLE' and guarantee['kind']=='exhaustive_finite':return 0
            return 'bottom'
        if intervention['subject']!=claim['subject']:return 'bottom'
        if kind=='necessity':
            if (intervention['kind']!='ablation' or meta['control_outcome']!='FOUND'
                    or not guarantee['control_receipt_sha256'] or not guarantee['receipt_sha256']):
                return 'bottom'
            if meta['outcome']=='FOUND' and guarantee['kind']=='witness':return 0
            if meta['outcome']=='PROVEN_UNREACHABLE' and guarantee['kind']=='exhaustive_finite':return 1
            return 'bottom'
        wanted='bounded_cost' if kind=='cost' else 'temporal_contrast'
        if (guarantee['kind']!=wanted or not guarantee['receipt_sha256']
                or not guarantee['control_receipt_sha256'] or meta['control_outcome']!='FOUND'
                or meta['outcome']=='UNKNOWN' or self._claim_verifier is None):
            return 'bottom'
        if kind=='cost' and meta['outcome']!='FOUND':
            return 'bottom'
        # Domain-specific role/cost proofs require a registered trusted verifier.
        return observation(self._claim_verifier(payload,dict(claim)))
