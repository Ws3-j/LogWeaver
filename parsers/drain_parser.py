"""Drain3-based log template parser."""
import os
import re

from tqdm import tqdm
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from config.paths import PROJECT_ROOT
from config.logging import get_logger


class Drain3Parser:
    def __init__(self, config_file, persistence_folder):
        self.config = TemplateMinerConfig()
        self.logger = get_logger('drain', 'drain.log')
        if not os.path.exists(config_file):
            self.logger.info('No configuration file specified, use default values for Drain.')
        else:
            self.logger.info('Load Drain configuration from %s' % config_file)
            self.config.load(config_file)
        self.config.profiling_enabled = False
        persistence_folder = os.path.join(
            persistence_folder,
            'ibm_drain_depth-' + str(self.config.drain_depth)
            + '_st-' + str(self.config.drain_sim_th))
        self.persistence_folder = persistence_folder
        if not os.path.exists(persistence_folder):
            self.logger.warning('Persistence folder does not exist, creating one.')
            os.makedirs(persistence_folder)
        persistence_file = os.path.join(persistence_folder, 'persistence')
        self.logger.info('Searching for target persistence file %s' % persistence_file)
        persistence_file = os.path.join(persistence_folder, persistence_file)
        fp = FilePersistence(persistence_file)
        self.parser = TemplateMiner(persistence_handler=fp, config=self.config)
        self.load('File', persistence_file)

    def parse_file(self, in_file, remove_cols=None, clean=False):
        self.logger.info('Start parsing input file %s' % in_file)
        with open(in_file, 'r', encoding='utf-8') as reader:
            if remove_cols:
                self.logger.info('Removing columns: [%s]' % (' '.join([str(x) for x in remove_cols])))
            for line in tqdm(reader.readlines()):
                line = line.strip()
                if remove_cols:
                    line = self.remove_columns(line, remove_cols, clean=clean)
                self.parser.add_log_message(line)
        self.parser.save_state('Finish parsing.')
        with open(os.path.join(self.persistence_folder, 'NC_templates.txt'), 'w', encoding='utf-8') as writer:
            for cluster in self.parser.drain.clusters:
                writer.write(str(cluster) + '\n')
        self.logger.info('Parsing file finished.')
        return self.parser.drain.clusters

    def generate_logformat_regex(self, logformat):
        """Function to generate regular expression to split log messages."""
        headers = []
        splitters = re.split(r'(<[^<>]+>)', logformat)
        regex = ''
        for k in range(len(splitters)):
            if k % 2 == 0:
                splitter = re.sub(' +', r'\\s+', splitters[k])
                regex += splitter
            else:
                header = splitters[k].strip('<').strip('>')
                regex += '(?P<%s>.*?)' % header
                headers.append(header)
        regex = re.compile('^' + regex + '$')
        return headers, regex

    def _pre_process(self, line):
        headers, regex = self.generate_logformat_regex(
            r'<Logrecord> <Date> <Time> <Pid> <Level> <Component> \[<ADDR>\] <Content>')
        match = regex.search(line.strip())
        if match is not None:
            message = [match.group(header) for header in headers]
            return message[-1]
        else:
            return ''

    def parse_file_os(self, in_file, ab_in_file, remove_cols=None, clean=False):
        self.logger.info('Start parsing input file %s' % in_file)
        with open(in_file, 'r', encoding='utf-8') as reader:
            for line in tqdm(reader.readlines()):
                line = self._pre_process(line).strip()
                self.parser.add_log_message(line)
        self.logger.info('Start parsing input file %s' % ab_in_file)
        with open(ab_in_file, 'r', encoding='utf-8') as reader:
            for line in tqdm(reader.readlines()):
                line = self._pre_process(line).strip()
                self.parser.add_log_message(line)
        self.parser.save_state('Finish parsing.')
        with open(os.path.join(self.persistence_folder, 'NC_templates.txt'), 'w', encoding='utf-8') as writer:
            for cluster in self.parser.drain.clusters:
                writer.write(str(cluster) + '\n')
        self.logger.info('Parsing file finished.')
        return self.parser.drain.clusters

    def remove_columns(self, line, remove_cols, clean=False):
        tokens = line.split()
        after_remove = []
        for i, token in enumerate(tokens):
            if i not in remove_cols:
                after_remove.append(token)
        line = ' '.join(after_remove)
        return line if not clean else re.sub(r'[\*\.\?\+\$\^\[\]\(\)\{\}\|\\/]', r'', ' '.join(after_remove))

    def parse_line(self, in_line, remove_cols=None, save_right_after=False):
        line = in_line.strip()
        if remove_cols:
            line = self.remove_columns(line, remove_cols)
        self.parser.add_log_message(line)
        if save_right_after:
            self.parser.save_state('Saving as required')
        return self.parser.drain.clusters

    def match(self, inline):
        return self.parser.match(inline)

    def load(self, type, input):
        if type == 'File':
            if not os.path.exists(input):
                self.logger.info('Persistence file %s not found, please train a new one.' % input)
                self.to_update = True
            else:
                self.logger.info('Persistence file found, loading.')
                self.to_update = False
                fp = FilePersistence(input)
                self.parser = TemplateMiner(config=self.config, persistence_handler=fp)
                self.parser.load_state()
                self.logger.info('Loaded.')
        else:
            self.logger.error('We are currently not supporting other types of persistence.')
            raise NotImplementedError
