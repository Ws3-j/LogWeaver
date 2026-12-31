import sys
import os
import re
import logging
from collections import OrderedDict

sys.path.extend([".", ".."])

from constants import *
from tqdm import tqdm
from preprocessing.base_loader import BasicDataLoader


class OSLoader(BasicDataLoader):
    def __init__(self, in_file=None, ab_in_file=None,
                 normal_files=None,
                 window_size=20,
                 dataset_base=os.path.join(PROJECT_ROOT, 'dataset/OpenStack'),
                 semantic_repr_func=None):
        super(OSLoader, self).__init__()

        self.logger = logging.getLogger('OSLoader')
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False

        if not self.logger.handlers:
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setLevel(logging.DEBUG)
            console_handler.setFormatter(
                logging.Formatter("%(asctime)s - %(name)s - "
                                  + SESSION + " - %(levelname)s: %(message)s"))

            file_handler = logging.FileHandler(
                os.path.join(LOG_ROOT, 'OSLoader.log'))
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s - %(name)s - "
                                  + SESSION + " - %(levelname)s: %(message)s"))

            self.logger.addHandler(console_handler)
            self.logger.addHandler(file_handler)

        self.logger.info(
            'Construct self.logger success, current working directory: %s, '
            'logs will be written in %s' % (os.getcwd(), LOG_ROOT))

        if normal_files is None:
            normal_files = [in_file] if in_file else []
        elif isinstance(normal_files, str):
            normal_files = [normal_files]

        self.normal_files = [p for p in normal_files if p]
        self.ab_in_file = ab_in_file
        self.window_size = int(window_size)
        self.dataset_base = dataset_base
        self.semantic_repr_func = semantic_repr_func

        self.log_format = (
            r'<Logrecord> <Date> <Time> <Pid> <Level> <Component> '
            r'\$$<ADDR>\$$ <Content>'
        )

        self.in_file = self._ensure_merged_normal_file()
        self._load_raw_log_seqs()

    def _ensure_merged_normal_file(self):
        if not self.normal_files:
            return self.in_file

        if len(self.normal_files) == 1:
            return self.normal_files[0]

        os.makedirs(self.dataset_base, exist_ok=True)
        merged_path = os.path.join(
            self.dataset_base, 'openstack_merged_normal.log')

        expected_lines = 0
        for path in self.normal_files:
            expected_lines += self._count_lines(path)

        need_rebuild = not os.path.exists(merged_path)

        if not need_rebuild:
            merged_lines = self._count_lines(merged_path)
            need_rebuild = (merged_lines != expected_lines)

        if need_rebuild:
            self.logger.info(
                'Build merged normal file: %s, expected_lines=%d'
                % (merged_path, expected_lines))
            with open(merged_path, 'w', encoding='utf-8') as writer:
                for path in self.normal_files:
                    with open(path, 'r', encoding='utf-8') as reader:
                        for line in reader:
                            writer.write(
                                line if line.endswith('\n') else line + '\n')
        else:
            self.logger.info(
                'Load merged normal file: %s, lines=%d'
                % (merged_path, expected_lines))

        return merged_path

    @staticmethod
    def _count_lines(path):
        with open(path, 'r', encoding='utf-8') as reader:
            return sum(1 for _ in reader)

    def generate_logformat_regex(self, logformat):
        headers = []
        splitters = re.split(r'(<[^<>]+>)', logformat)
        regex = ''

        for k in range(len(splitters)):
            if k % 2 == 0:
                splitter = re.sub(
                    r' +', lambda _: r'\s+', splitters[k])
                regex += splitter
            else:
                header = splitters[k].strip('<').strip('>')
                regex += '(?P<%s>.*?)' % header
                headers.append(header)

        regex = re.compile('^' + regex + '$')
        return headers, regex

    def _pre_process(self, line):
        headers, regex = self.generate_logformat_regex(self.log_format)
        match = regex.search(line.strip())

        if match is not None:
            message = [match.group(header) for header in headers]
            return message[-1]

        return ''

    def _get_sources(self):
        sources = []

        if self.in_file:
            sources.append((self.in_file, 'Normal'))

        if self.ab_in_file:
            sources.append((self.ab_in_file, 'Anomalous'))

        return sources

    def _load_cached_raw_log_seqs(self, sequence_file, label_file):
        with open(sequence_file, 'r', encoding='utf-8') as reader:
            for line in tqdm(reader.readlines()):
                tokens = line.strip().split(':', 1)
                if len(tokens) != 2:
                    continue

                block = tokens[0]
                seq = tokens[1].split()

                if block not in self.block2seqs:
                    self.block2seqs[block] = []
                    self.blocks.append(block)

                self.block2seqs[block] = [int(x) for x in seq]

        with open(label_file, 'r', encoding='utf-8') as reader:
            for line in reader.readlines():
                tokens = line.strip().split(':', 1)
                if len(tokens) != 2:
                    continue

                block_id, label = tokens
                self.block2label[block_id] = label

    def _build_raw_log_seqs(self, sources, sequence_file, label_file):
        self.block2seqs = OrderedDict()
        self.blocks = []
        self.block2label = OrderedDict()

        block_idx = 0
        log_id = 0

        for path, label in sources:
            with open(path, 'r', encoding='utf-8') as reader:
                lines = reader.readlines()

            self.logger.info(
                'Loaded %d lines from %s (label=%s)'
                % (len(lines), os.path.basename(path), label))

            for start in range(0, len(lines), self.window_size):
                chunk = lines[start:start + self.window_size]
                if not chunk:
                    continue

                length = len(chunk)
                block = str(block_idx)

                self.block2seqs[block] = list(
                    range(log_id, log_id + length))
                self.blocks.append(block)
                self.block2label[block] = label

                block_idx += 1
                log_id += length

        with open(sequence_file, 'w', encoding='utf-8') as writer:
            for block in self.blocks:
                writer.write(
                    ':'.join([
                        block,
                        ' '.join([str(x) for x in self.block2seqs[block]])
                    ]) + '\n')

        with open(label_file, 'w', encoding='utf-8') as writer:
            for block in self.blocks:
                writer.write(
                    ':'.join([block, self.block2label[block]]) + '\n')

        self.logger.info(
            'Rebuilt raw log sequences. blocks=%d, total_logs=%d'
            % (len(self.blocks), log_id))

    def _load_raw_log_seqs(self):
        sequence_file = os.path.join(
            self.dataset_base, 'raw_log_seqs.txt')
        label_file = os.path.join(
            self.dataset_base, 'label.txt')

        sources = self._get_sources()
        expected_total = sum(self._count_lines(path) for path, _ in sources)

        if os.path.exists(sequence_file) and os.path.exists(label_file):
            self.logger.info(
                'Start load from previous extraction. File path %s'
                % sequence_file)

            self._load_cached_raw_log_seqs(sequence_file, label_file)

            cached_total = sum(
                len(seq) for seq in self.block2seqs.values())

            if cached_total == expected_total and \
                    len(self.block2label) == len(self.blocks):
                self.logger.info(
                    'Cached sequences are valid. blocks=%d, total_logs=%d'
                    % (len(self.blocks), cached_total))
            else:
                self.logger.warning(
                    'Cached sequences are stale. '
                    'cached_total=%d, expected_total=%d, '
                    'cached_blocks=%d, cached_labels=%d. Rebuild now.'
                    % (cached_total,
                       expected_total,
                       len(self.blocks),
                       len(self.block2label)))
                self._build_raw_log_seqs(
                    sources, sequence_file, label_file)
        else:
            self.logger.info(
                'Start loading OpenStack log sequences, window_size=%d'
                % self.window_size)
            self._build_raw_log_seqs(
                sources, sequence_file, label_file)

        self.logger.info(
            'Extraction finished successfully. blocks=%d'
            % len(self.blocks))


if __name__ == '__main__':
    from representations.templates.template_tfidf import SimpleTemplateTfIdf

    semantic_encoder = SimpleTemplateTfIdf()
    base = os.path.join(PROJECT_ROOT, 'dataset/OpenStack')

    loader = OSLoader(
        normal_files=[
            os.path.join(base, 'openstack_normal1.log'),
            os.path.join(base, 'openstack_normal2.log'),
        ],
        ab_in_file=os.path.join(base, 'openstack_abnormal.log'),
        dataset_base=base,
        semantic_repr_func=semantic_encoder.present)

    loader.parse_by_IBM(
        config_file=os.path.join(PROJECT_ROOT, 'conf/OpenStack.ini'),
        persistence_folder=os.path.join(base, 'persistences'))
