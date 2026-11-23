"""Two fresh workers per stage, fail closed, never auto-retry research work."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments import libero_action_component_audit_execution as e


def child(module,stage,binding,console,environment):
    command=[sys.executable,'-m','experiments.'+module,'--stage',stage,'--binding',str(binding)]
    started=time.monotonic();peak=0
    with Path(console).open('x') as stream:
        process=subprocess.Popen(command,cwd=e.ROOT,env={**os.environ,**environment},stdout=stream,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic()-started>1800:raise RuntimeError('stage process wall cap exceeded')
                try:
                    for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
                        if line.startswith('VmRSS:'):peak=max(peak,int(line.split()[1])*1024)
                except FileNotFoundError:pass
                if peak>4*1024**3:raise RuntimeError('stage process resident cap exceeded')
                try:process.wait(timeout=.25)
                except subprocess.TimeoutExpired:pass
            e.require(process.returncode==0,'stage worker failed; see '+str(console))
        except BaseException:
            if process.poll() is None:process.kill();process.wait()
            raise
    return dict(module=module,pid=process.pid,exit_code=process.returncode,elapsed_seconds=time.monotonic()-started,peak_rss_bytes=peak,console=e.pin(console))


def execute(binding,stage):
    cfg,b=e.preflight(binding,stage);destination=Path(cfg['output'])
    log=e.ROOT/'logs/libero-task7-action-component-execution-20261119-v1'
    e.require(log.is_dir(),'persistent stage log directory required')
    records=[]
    try:
        for module,suffix in [('run_libero_action_component_audit','primary'),('audit_libero_action_component_audit','independent')]:
            records.append(child(module,stage,binding,log/f'{stage}-{suffix}.log',cfg['training_runtime_environment']))
        if stage=='preparation':
            base=Path(cfg['input_packet']['path']).parent;raw=base/'preparation.json';audit=base/'independent-audit.json'
            r=json.loads(raw.read_text());a=json.loads(audit.read_text())
            e.require(a['status']=='passed_independent_source_packet_audit' and a['preparation']==e.pin(raw)
                and a['packet']==r['packet'] and a['feature_hash']==cfg['input_packet']['feature_hash_expected'],'source packet audit not admitted')
            receipt=dict(status='complete_audited_source_packet',formal_result=False,science=e.pin(e.science.CONFIG),binding=e.pin(binding),
                preparation=e.pin(raw),audit=e.pin(audit),packet=r['packet'],feature_hash=a['feature_hash'],processes=records,optimizer_updates=0,native_steps=0)
        else:
            base=destination/'probe';raw=base/'result.json';audit=base/'independent-audit.json'
            r=json.loads(raw.read_text());a=json.loads(audit.read_text())
            e.require(a['status']=='passed_independent_action_component_audit' and a['primary']==e.pin(raw)
                and a['decision']==r['decision'] and a['supplemental_requested_signal']==r['supplemental_requested_signal'],'component independent audit not admitted')
            receipt=dict(status='complete_independently_audited_action_component_probe',formal_result=False,science=e.pin(e.science.CONFIG),binding=e.pin(binding),
                primary=e.pin(raw),audit=e.pin(audit),decision=a['decision'],supplemental_requested_signal=a['supplemental_requested_signal'],
                processes=records,optimizer_updates=0,native_steps=0,v7_training_executed=False)
        e.write_new(base/'completion.json',receipt)
        return dict(status=receipt['status'],completion=e.pin(base/'completion.json'),process_seconds=sum(r['elapsed_seconds'] for r in records),
            decision=receipt.get('decision'),supplemental_requested_signal=receipt.get('supplemental_requested_signal'))
    except BaseException as error:
        e.write_new(log/f'{stage}-driver-failure.json',dict(status='stopped_without_automatic_retry',error=repr(error),completed_processes=records));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['preparation','probe'],required=True);parser.add_argument('--binding',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(execute(args.binding,args.stage),allow_nan=False))
