import sys
import csv
import re
import logging
from collections import Counter

sys.path.extend([".", ".."])
from constants import *
from preprocessing.base_loader import BasicDataLoader


class TBLoader(BasicDataLoader):
    def __init__(self, in_file=None, structured_file=None,
                 window_size=100, max_lines=16000000,
                 dataset_base=os.path.join(PROJECT_ROOT, "dataset/Thunderbird"),
                 semantic_repr_func=None,
                 use_prebuilt_templates=True):
        super(TBLoader, self).__init__()

        self.logger = logging.getLogger('TBLoader')
        self.logger.setLevel(logging.DEBUG)
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - " + SESSION + " - %(levelname)s: %(message)s"))
        file_handler = logging.FileHandler(os.path.join(LOG_ROOT, 'TBLoader.log'))
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - " + SESSION + " - %(levelname)s: %(message)s"))
        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)

        if not os.path.exists(in_file):
            self.logger.error('Input file not found: %s' % in_file)
            exit(1)
        if not os.path.exists(structured_file):
            self.logger.error('Structured file not found: %s' % structured_file)
            exit(1)

        self.in_file = in_file
        self.structured_file = structured_file
        self.window_size = int(window_size)
        self.max_lines = int(max_lines)
        self.dataset_base = dataset_base
        self.log_format = r'<Label> <Timestamp> <Date> <Node> <Month> <Day> <Time> <Component> $$<Pid>$$: <Content>'
        self.use_prebuilt_templates = use_prebuilt_templates
        if not os.path.exists(self.dataset_base):
            os.makedirs(self.dataset_base)
        self._load_raw_log_seqs()
        self.semantic_repr_func = semantic_repr_func

    def _read_labels(self):
        labels = []
        with open(self.in_file, 'r', encoding='utf-8', errors='replace') as reader:
            for line in reader:
                if self.max_lines > 0 and len(labels) >= self.max_lines:
                    break
                s = line.strip()
                labels.append(s.split()[0] if s else '-')
        n_alert = sum(1 for x in labels if x != '-')
        self.logger.info('Raw label tokens: lines=%d, alerts=%d, rate=%.4f'
                         % (len(labels), n_alert, n_alert / max(1, len(labels))))
        if n_alert == len(labels):
            self.logger.warning('Every first token is non "-". Check raw log label column.')
        return labels

    def _load_raw_log_seqs(self):
        sequence_file = os.path.join(self.dataset_base, 'raw_log_seqs.txt')
        label_file = os.path.join(self.dataset_base, 'label.txt')

        if os.path.exists(sequence_file) and os.path.exists(label_file):
            self.logger.info('Start load from previous extraction. File path %s' % sequence_file)
            with open(sequence_file, 'r', encoding='utf-8') as reader:
                for line in tqdm(reader.readlines()):
                    tokens = line.strip().split(':')
                    block = tokens[0]
                    seq = tokens[1].split()
                    if block not in self.block2seqs:
                        self.block2seqs[block] = []
                        self.blocks.append(block)
                    self.block2seqs[block] = [int(x) for x in seq]
            with open(label_file, 'r', encoding='utf-8') as reader:
                for line in reader.readlines():
                    block_id, label = line.strip().split(':')
                    self.block2label[block_id] = label
        else:
            self.logger.info('Start loading Thunderbird log sequences, window_size=%d' % self.window_size)
            labels = self._read_labels()
            block_idx = 0
            log_id = 0
            for start in range(0, len(labels), self.window_size):
                chunk = labels[start:start + self.window_size]
                is_anom = any(x != '-' for x in chunk)
                block = str(block_idx)
                self.block2seqs[block] = list(range(log_id, log_id + len(chunk)))
                self.blocks.append(block)
                self.block2label[block] = 'Anomalous' if is_anom else 'Normal'
                block_idx += 1
                log_id += len(chunk)
            with open(sequence_file, 'w', encoding='utf-8') as writer:
                for block in self.blocks:
                    writer.write(':'.join([block, ' '.join([str(x) for x in self.block2seqs[block]])]) + '\n')
            with open(label_file, 'w', encoding='utf-8') as writer:
                for block in self.blocks:
                    writer.write(':'.join([block, self.block2label[block]]) + '\n')

        n_anom = sum(1 for b in self.blocks if self.block2label[b] == 'Anomalous')
        self.logger.info('Extraction finished. blocks: %d, anomalous: %d, rate: %.4f'
                         % (len(self.blocks), n_anom, n_anom / max(1, len(self.blocks))))

    def parse_by_IBM(self, config_file=None, persistence_folder=None, **kwargs):
        if not self.use_prebuilt_templates:
            self.logger.info('Fallback to Drain parsing.')
            return super(TBLoader, self).parse_by_IBM(
                config_file=config_file, persistence_folder=persistence_folder)

        self.logger.info('Build event sequences from existing structured CSV. Skip Drain.')
        line2eid = []
        id2template = {}
        n_bad_eid = 0
        with open(self.structured_file, 'r', encoding='utf-8', errors='replace', newline='') as reader:
            cr = csv.reader(reader)
            header = next(cr, None)
            if header is None:
                raise RuntimeError('Empty structured CSV: %s' % self.structured_file)
            lowered = [str(x).strip().lower() for x in header]
            eid_idx = lowered.index('eventid') if 'eventid' in lowered else 2
            tmpl_idx = lowered.index('eventtemplate') if 'eventtemplate' in lowered else 3
            self.logger.info('Structured header: %s' % header)
            for row in cr:
                if self.max_lines > 0 and len(line2eid) >= self.max_lines:
                    break
                if not row:
                    line2eid.append(0)
                    continue
                raw_eid = row[eid_idx] if eid_idx < len(row) else ''
                m = re.search(r'\d+', str(raw_eid))
                if m is None:
                    n_bad_eid += 1
                    eid = 0
                else:
                    eid = int(m.group(0))
                line2eid.append(eid)
                if eid not in id2template:
                    id2template[eid] = row[tmpl_idx] if tmpl_idx < len(row) else ''
            self.logger.info('Bad EventId rows: %d / %d' % (n_bad_eid, len(line2eid)))

        if self.semantic_repr_func is None:
            raise RuntimeError('semantic_repr_func is required for prebuilt template path')

        self.block2eventseq = {}
        for block in self.blocks:
            self.block2eventseq[block] = [
                line2eid[i] if i < len(line2eid) else 0
                for i in self.block2seqs[block]]

        encoded = self.semantic_repr_func(id2template)
        if isinstance(encoded, dict):
            self.id2embed = encoded
        else:
            self.id2embed = {eid: encoded for eid in sorted(id2template)}
        self.logger.info('Embedded templates: %d' % len(self.id2embed))

        self.id2label = dict(id2template)
        self.label2id = {v: k for k, v in id2template.items()}
        self.templates = [id2template[e] for e in sorted(id2template)]

        counts = Counter(line2eid)
        base_persist = persistence_folder or os.path.join(self.dataset_base, 'persistences')
        out_dir = os.path.join(base_persist, 'thunderbird_prebuilt')
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        nc_path = os.path.join(out_dir, 'NC_templates.txt')
        with open(nc_path, 'w', encoding='utf-8') as writer:
            for eid in sorted(id2template):
                writer.write('ID=%d     : size=%d   : %s\n'
                             % (eid, counts.get(eid, 0), id2template[eid]))

        self.logger.info('Fast parse done: lines=%d, templates=%d, blocks=%d, NC=%s'
                         % (len(line2eid), len(id2template), len(self.blocks), nc_path))


if __name__ == '__main__':
    from representations.templates.template_tfidf import SimpleTemplateTfIdf
    semantic_encoder = SimpleTemplateTfIdf()
    loader = TBLoader(
        in_file=os.path.join(PROJECT_ROOT, 'dataset/Thunderbird/Thunderbird_full.log'),
        structured_file=os.path.join(PROJECT_ROOT, 'dataset/Thunderbird/Thunderbird_full.log_structured.csv'),
        dataset_base=os.path.join(PROJECT_ROOT, 'dataset/Thunderbird'),
        window_size=100,
        max_lines=16000000,
        semantic_repr_func=semantic_encoder.present)
    loader.parse_by_IBM(
        config_file=os.path.join(PROJECT_ROOT, 'conf/Thunderbird.ini'),
        persistence_folder=os.path.join(PROJECT_ROOT, 'dataset/Thunderbird/persistences'))
    print('blocks:', len(loader.blocks))
