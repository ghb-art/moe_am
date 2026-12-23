"""Collect D1 receipts and remove only verified, exited containers from this run."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import time

from . import wc_queue, wc_run, wc_report, wc_dashboard
from .common import atomic_json, now, read_json, sha_file


def validated_container(info, attempt, cfg, proof, release):
    tag = release['attempt_tag']
    launch = read_json(attempt/'launch.json')
    gpu = release['gpu_release']
    state = info['State']
    attrs = info['Config']
    labels = attrs['Labels']
    name = release['name']
    job = wc_run.EXECUTION/'jobs'/(proof['stage']+'_'+proof['attempt']+'.json')
    if not (release['released'] is True and not release['errors'] and gpu['verified'] is True
            and gpu['remaining_owned_gpu'] == [] and info['Id'] == release['container_id']
            and launch['gpu'] is True and launch['name'] == name and name.startswith('moe-am-')
            and info['Name'] == '/'+name and info['Image'] == cfg['image']
            and re.fullmatch('[0-9a-f]{32}',tag) and tag == launch['attempt_tag']
            and labels['moe-am-experiment'] == 'true' and labels['moe-am-c4-aux-attempt'] == tag
            and str(attempt/'kernel_approved.json') in attrs['Cmd']
            and attrs['Cmd'][-7:] == ['python3','-B','-m',wc_run.ENTRY,'worker','--job',str(job)]
            and state['Status']=='exited' and state['ExitCode']==0 and not state['Running']
            and not state['OOMKilled'] and not state['Pid']):
        raise ValueError('Unverified container, refusing cleanup')
    return info['Id']


def remove_exited(attempt, cfg, proof, release):
    cid = release['container_id']
    if not re.fullmatch('[0-9a-f]{64}', cid):
        raise ValueError('Missing full container ID')
    present = subprocess.check_output(
        ['docker','container','ls','-a','--no-trunc','--format','{{.ID}}','--filter','id='+cid],
        text=True,timeout=10).splitlines()
    if not present:
        return 'already absent'
    if present != [cid]:
        raise ValueError('Unexpected container ID')
    info, = json.loads(subprocess.check_output(['docker','container','inspect',cid],timeout=10))
    verified = validated_container(info, attempt, cfg, proof, release)
    subprocess.run(['docker','container','rm',verified], check=True, timeout=30, capture_output=True)
    return 'removed'


def collect(model, task, cleanup):
    output, cfg, proof = wc_run.accepted(model,task,'d1')
    if task == 'maps':
        wc_run.module('finemoe').verify_maps(model,output/'maps')
    elif task == 'calibrate':
        wc_run.module('promoe').verify(model,output)
    owner = read_json(wc_run.ROOT/'owners'/(proof['stage']+'.json'))
    attempt = Path(owner['attempt'])
    release = read_json(attempt/'release.json')
    terminal = read_json(attempt/'terminal.json')
    start = terminal['StartedAt']
    end = terminal['FinishedAt']
    meta = dict(start=start, finish=end, proof=proof, config=cfg,
                terminal_sha256=owner['terminal_sha256'], release_sha256=owner['release_sha256'],
                settings=read_json(output/'settings.json'), gpu_release=release['gpu_release']['verified'])
    if cleanup:
        meta['temporary_container']=remove_exited(attempt,cfg,proof,release)
    return meta


def build(cleanup=False):
    report = wc_report.build(tier='d1')
    if not report['complete'] or report['measured_requests']!=800:
        raise ValueError('Incomplete D1 matrix')
    folder = Path(report['folder'])
    wc_dashboard.publish(folder,folder/'comparison.html','d1')
    receipts = {f'{m}/{t}':collect(m,t,cleanup) for m,t in wc_queue.D1_PLAN}
    if len(receipts)!=14:
        raise ValueError('Missing D1 receipt')
    for name, expected in [('summary',10), ('per_request',800), ('category',80)]:
        with (folder/(name+'.csv')).open(encoding='utf8') as f:
            if len(list(csv.DictReader(f)))!=expected:
                raise ValueError('Unexpected row count in '+name)
    atomic_json(folder/'receipts.json',dict(verified=now(), runs=receipts, hashes={
        name:sha_file(folder/name) for name in ('summary.csv','category.csv','per_request.csv','report.md','comparison.html')}))
    return folder


def wait():
    while True:
        state=wc_queue.current('d1')['queue']
        if state['phase']=='complete':
            return
        if state['phase'] in ('report_failed', 'attention'):
            raise RuntimeError('Review queue errors before re-running')
        rc = subprocess.run(['systemctl','is-active','--quiet',wc_queue.UNIT],timeout=10).returncode
        if rc and wc_queue.current('d1')['queue']['phase']!='complete':
            raise RuntimeError('D1 queue stopped')
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', action='store_true')
    p.add_argument('--remove-exited', action='store_true')
    args=p.parse_args()
    if args.wait:
        wait()
    print(build(args.remove_exited))
