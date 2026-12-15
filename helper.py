import json

LABELS = ['refund', 'delivery_delay', 'cancel_order', 'payment_problem',
          'account_locked', 'product_question', 'complaint', 'other']

SYSTEM = ('You classify Egyptian-Arabic customer support messages. '
          'Reply with exactly one label from: ' + ', '.join(LABELS) +
          '. Output only the label.')

import logging, sys

def get_logger(name, logfile):
    # prints to the screen and appends to a log file
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        log.propagate = False
        fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s', '%H:%M:%S')
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(logfile, encoding='utf-8')):
            h.setFormatter(fmt)
            log.addHandler(h)
    return log

def load(path):
    return [json.loads(line) for line in open(path, encoding='utf-8')]

def parse(text):
    t = text.strip().lower()
    for lab in LABELS:
        if t.startswith(lab):
            return lab
    return 'INVALID'