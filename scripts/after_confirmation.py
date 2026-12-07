"""Continue only after all search128 selections are complete; no test tuning."""
import json
import time

from campaign import ROOT, run
from confirm_survivors import active


def main():
    while any(active(s) for s in ('complete_confirmation.py', 'confirm_survivors.py', 'continue_refinements.py')):
        time.sleep(15)
    for model in ('pixart', 'sana', 'flux'):
        path = ROOT / f'results/{model}/selection/confirm128.json'
        if not path.exists():
            raise RuntimeError('Confirmation stopped before completing ' + model)
        record = json.loads(path.read_text())
        if record['stage'] != 'confirm' or record['sample_count'] != 128 or record['held_out_test_used_for_selection']:
            raise ValueError('Invalid search128 confirmation: ' + model)
    run(['scripts/report_confirmation.py'], ROOT / 'artifacts/logs/confirmation_report.log')
    run(['scripts/freeze_confirmed_campaign.py'], ROOT / 'artifacts/logs/freeze_campaign.log')
    run(['scripts/execute_frozen_campaign.py'], ROOT / 'artifacts/logs/execute_frozen_campaign.log')
    print('ALL FROZEN CAMPAIGN STAGES COMPLETED; interpret actual final evidence', flush=True)


if __name__ == '__main__':
    main()
