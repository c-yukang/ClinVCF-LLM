from __future__ import annotations
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from scis_common.prompt_templates import FEWSHOTS, INSTRUCTION, PROMPT_VERSION
UNKNOWN_VALUES = {'', 'na', 'n/a', 'none', 'null', 'unknown', 'unknow', '.'}
EVIDENCE_GROUPS = ('disease', 'variant_annotation', 'segregation', 'phenotype')

def safe(value: Any, default: str='NA') -> str:
    if value is None:
        return default
    text = str(value).strip()
    return default if text.lower() in UNKNOWN_VALUES else text

def zh_bool(value: Any) -> str:
    text = '' if value is None else str(value).strip().lower()
    if text in {'yes', 'true', 'y', '1', '是'}:
        return '是'
    if text in {'no', 'false', 'n', '0', '否'}:
        return '否'
    if text in UNKNOWN_VALUES:
        return '未知'
    return str(value)

def zh_zygosity(value: Any) -> str:
    text = '' if value is None else str(value).strip()
    mapping = {'het': '杂合', 'hom': '纯合', 'hemi': '半合子', 'heterozygous': '杂合', 'homozygous': '纯合', 'hemizygous': '半合子'}
    if text.lower() in UNKNOWN_VALUES:
        return '未知'
    return mapping.get(text.lower(), text)

def _parse_disease_list(raw: Any) -> List[Tuple[str, str]]:
    text = safe(raw)
    if text == 'NA':
        return []
    items = re.split('[\\r\\n;；]+', text)
    parsed: List[Tuple[str, str]] = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        if '/' in item:
            (name, mode) = item.rsplit('/', 1)
            parsed.append((name.strip(), mode.strip()))
        else:
            parsed.append((item, ''))
    return parsed

def build_case_text(record: Mapping[str, Any], masked_evidence_groups: Sequence[str]=()) -> str:
    masked = set(masked_evidence_groups)
    unknown_groups = sorted(masked - set(EVIDENCE_GROUPS))
    if unknown_groups:
        raise ValueError(f'Unknown evidence groups: {unknown_groups}')
    variant = record.get('variant', {}) or {}
    phenotype = record.get('phenotype', {}) or {}
    family_members = record.get('family_members', []) or []
    lines: List[str] = []

    def add(label: str, value: Any) -> None:
        text = safe(value)
        if text != 'NA':
            lines.append(f'{label}: {text}')
    add('基因', variant.get('gene'))
    if 'disease' in masked:
        lines.append('基因-疾病与遗传方式证据: [本训练/审计视图中遮蔽]')
    else:
        diseases = _parse_disease_list(variant.get('disease_inheritance', record.get('disease_inheritance')))
        if diseases:
            lines.append('变异可能相关的疾病:')
            for (name, mode) in diseases:
                lines.append(f'- {name}' + (f'（遗传方式: {mode}）' if mode else ''))
    transcript = safe(variant.get('transcript'))
    hgvs_c = safe(variant.get('hgvs_c'))
    hgvs_p = safe(variant.get('hgvs_p'), default='不明')
    lines.append(f'变异: 转录本={transcript}; hgvs_c={hgvs_c}; hgvs_p={hgvs_p}')
    if 'variant_annotation' in masked:
        lines.append('变异注释、数据库、频率与计算预测证据: [本训练/审计视图中遮蔽]')
    else:
        add('外显子/内含子位置', variant.get('exin_id'))
        add('功能', variant.get('function'))
        add('rsID', variant.get('rsid'))
        add('ClinVar 临床意义', variant.get('clinvar_significance'))
        frequencies = variant.get('freq_info', {}) or {}
        freq_parts = []
        freq_names = {'dbsnp_af': 'dbSNP_AF', 'af_1000g': '1000G_AF', 'af_esp6500': 'ESP6500_AF', 'af_pvfd': 'PVFD_AF', 'af_gnomad': 'gnomAD_AF'}
        for (key, display_name) in freq_names.items():
            value = safe(frequencies.get(key))
            if value != 'NA':
                freq_parts.append(f'{display_name}={value}')
        if freq_parts:
            lines.append('人群频率: ' + '; '.join(freq_parts))
        predictions = variant.get('prediction', {}) or {}
        prediction_parts = [f'{k}={safe(v)}' for (k, v) in predictions.items() if safe(v) != 'NA']
        if prediction_parts:
            lines.append('计算预测: ' + '; '.join(prediction_parts))
    if 'phenotype' in masked:
        lines.append('患者人口学与表型证据: [本训练/审计视图中遮蔽]')
    else:
        sex_age = []
        sex = safe(phenotype.get('sex'))
        age = safe(phenotype.get('age_on_test'))
        if sex != 'NA':
            sex_age.append(sex)
        if age != 'NA':
            sex_age.append(f'{age}岁')
        if sex_age:
            lines.append('性别/年龄: ' + ' / '.join(sex_age))
    if 'segregation' in masked:
        lines.append('家系分离与家庭成员证据: [本训练/审计视图中遮蔽]')
    else:
        patient_status = zh_bool(record.get('patient_has_variant'))
        patient_zygosity = zh_zygosity(record.get('patient_Zygosity'))
        segregation = [f'患者携带变异={patient_status}', f'患者合子型={patient_zygosity}']
        for (role, status_key, zygosity_key) in (('父亲', 'father_has_variant', 'father_Zygosity'), ('母亲', 'mother_has_variant', 'mother_Zygosity')):
            status = zh_bool(record.get(status_key))
            segregation.append(f'{role}携带变异={status}')
            if status == '是':
                zygosity = zh_zygosity(record.get(zygosity_key))
                if zygosity != '未知':
                    segregation.append(f'{role}合子型={zygosity}')
        lines.append('家系分离情况: ' + '; '.join(segregation))
        if family_members:
            lines.append('家庭成员情况:')
            for member in family_members:
                role = safe(member.get('role'), default='家庭成员')
                member_pheno = safe(member.get('phenotype_text'))
                affected = zh_bool(member.get('affected'))
                details = []
                if affected != '未知':
                    details.append(f'受累={affected}')
                if 'phenotype' not in masked and member_pheno != 'NA':
                    details.append(member_pheno)
                lines.append(f'- {role}' + (': ' + '; '.join(details) if details else ''))
    if 'phenotype' not in masked:
        add('临床表型', phenotype.get('hpo_cn'))
        add('临床小结', phenotype.get('typical'))
        free_text = safe(phenotype.get('free_text'))
        if free_text != 'NA':
            lines.append('表型自由描述: ' + free_text.replace('\\n', ' ').replace('\n', ' '))
    return '\n'.join(lines)

def parse_compound_value(record: Mapping[str, Any]) -> float:
    value = (record.get('labels', {}) or {}).get('compound_candidate', 0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

def map_binary_labels(record: Mapping[str, Any], y2_positive_min_value: float=2.0) -> Tuple[float, float]:
    labels = record.get('labels', {}) or {}
    y1 = float(str(labels.get('is_pathogenic', 'negative')).strip().lower() == 'positive')
    y2 = float(parse_compound_value(record) >= y2_positive_min_value)
    return (y1, y2)

def candidate_identity(record: Mapping[str, Any]) -> str:
    variant = record.get('variant', {}) or {}
    fields = (record.get('family_id'), record.get('patient_id'), variant.get('gene'), variant.get('transcript'), variant.get('hgvs_c'), variant.get('hgvs_p'), variant.get('variant_name'))
    return '|'.join(('NA' if value is None else str(value) for value in fields))

def expand_jsonl_inputs(paths: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    seen = set()
    for path_text in paths:
        path = Path(path_text)
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(path.glob('*.jsonl'))
            if not candidates:
                raise FileNotFoundError(f'JSONL directory contains no top-level .jsonl files: {path}')
        else:
            raise FileNotFoundError(f'JSONL input does not exist: {path}')
        for candidate in candidates:
            canonical = str(candidate.resolve())
            if canonical in seen:
                continue
            seen.add(canonical)
            resolved.append(candidate)
    return resolved

def load_jsonl_files(paths: Sequence[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in expand_jsonl_inputs(paths):
        with path.open('r', encoding='utf-8') as handle:
            for (line_number, line) in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at {path}:{line_number}') from exc
                if not isinstance(record, dict):
                    raise ValueError(f'Expected object at {path}:{line_number}')
                record['_source_file'] = str(path)
                record['_source_line'] = line_number
                records.append(record)
    return records

def filter_patient_carriers(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    kept = [record for record in records if zh_bool(record.get('patient_has_variant')) == '是']
    return (kept, len(records) - len(kept))

def deduplicate_records(records: Sequence[Dict[str, Any]], y2_positive_min_value: float) -> Tuple[List[Dict[str, Any]], int]:
    kept: Dict[str, Dict[str, Any]] = {}
    labels_by_key: Dict[str, Tuple[float, float]] = {}
    duplicates = 0
    for record in records:
        key = candidate_identity(record)
        labels = map_binary_labels(record, y2_positive_min_value)
        if key in kept:
            if labels_by_key[key] != labels:
                first = kept[key]
                raise ValueError(f"Conflicting duplicate labels for candidate {key}: {first.get('_source_file')} vs {record.get('_source_file')}")
            duplicates += 1
            continue
        kept[key] = record
        labels_by_key[key] = labels
    return (list(kept.values()), duplicates)

def validate_family_disjoint(train_records: Sequence[Mapping[str, Any]], val_records: Sequence[Mapping[str, Any]]) -> None:
    train_families = {safe(r.get('family_id')) for r in train_records}
    val_families = {safe(r.get('family_id')) for r in val_records}
    overlap = sorted((train_families & val_families) - {'NA'})
    if overlap:
        raise ValueError(f'Train/validation family leakage detected: {overlap[:20]}')

@dataclass(frozen=True)
class LabelStatistics:
    total: int
    y1_positive: int
    y1_negative: int
    y2_positive: int
    y2_negative: int
    families: int

def label_statistics(records: Sequence[Mapping[str, Any]], y2_positive_min_value: float) -> LabelStatistics:
    labels = [map_binary_labels(r, y2_positive_min_value) for r in records]
    y1_positive = sum((int(y1) for (y1, _) in labels))
    y2_positive = sum((int(y2) for (_, y2) in labels))
    return LabelStatistics(total=len(records), y1_positive=y1_positive, y1_negative=len(records) - y1_positive, y2_positive=y2_positive, y2_negative=len(records) - y2_positive, families=len({safe(r.get('family_id')) for r in records}))

def oversample_y1_positives(records: Sequence[Dict[str, Any]], target_ratio: float, max_repeats: int, seed: int, y2_positive_min_value: float) -> List[Dict[str, Any]]:
    if target_ratio <= 0 or max_repeats <= 1:
        return list(records)
    positive = [r for r in records if map_binary_labels(r, y2_positive_min_value)[0] == 1.0]
    negative_count = len(records) - len(positive)
    if not positive or negative_count == 0:
        return list(records)
    target_positive_count = math.ceil(target_ratio * negative_count / (1.0 - target_ratio))
    additional_needed = max(0, target_positive_count - len(positive))
    additional_needed = min(additional_needed, len(positive) * (max_repeats - 1))
    pool = positive * (max_repeats - 1)
    rng = random.Random(seed)
    rng.shuffle(pool)
    output = list(records) + pool[:additional_needed]
    rng.shuffle(output)
    return output

class StructuredPromptEncoder:

    def __init__(self, tokenizer: Any, max_length: int, cls_token: str, include_fewshots: bool, case_head_fraction: float, readout_mode: str='cls'):
        if readout_mode not in {'cls', 'eos', 'last_token'}:
            raise ValueError('readout_mode must be one of: cls, eos, last_token')
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cls_token = cls_token
        self.readout_mode = readout_mode
        self.case_head_fraction = case_head_fraction
        examples = f'\n\n[Examples]\n{FEWSHOTS}' if include_fewshots else ''
        self.prefix_text = f'[Instruction]\n{INSTRUCTION}{examples}\n\n--- 待分析案例 ---\n'
        if readout_mode == 'cls':
            self.readout_id = tokenizer.convert_tokens_to_ids(cls_token)
            if self.readout_id is None or self.readout_id == tokenizer.unk_token_id:
                raise ValueError(f'Invalid CLS readout token: {cls_token}')
            self.suffix_text = f'\n\n[病例级双任务判别位置]\n{cls_token}'
        elif readout_mode == 'eos':
            if tokenizer.eos_token is None or tokenizer.eos_token_id is None:
                raise ValueError('readout_mode=eos requires a tokenizer EOS token')
            self.readout_id = int(tokenizer.eos_token_id)
            self.suffix_text = f'\n\n[病例级双任务判别位置]\n{tokenizer.eos_token}'
        else:
            self.readout_id = None
            self.suffix_text = '\n\n[病例级双任务判别位置]'
        self.prefix_ids = tokenizer(self.prefix_text, add_special_tokens=False)['input_ids']
        self.suffix_ids = tokenizer(self.suffix_text, add_special_tokens=False)['input_ids']
        self.special_token_overhead = len(tokenizer.build_inputs_with_special_tokens([]))
        self.case_budget = max_length - len(self.prefix_ids) - len(self.suffix_ids) - self.special_token_overhead
        if self.case_budget < 64:
            raise ValueError('The static instruction/few-shot prompt leaves fewer than 64 tokens for the case. Increase max_length or disable few-shots.')
        self.omission_ids = tokenizer('\n[病例正文中部因长度限制省略]\n', add_special_tokens=False)['input_ids']

    @property
    def prompt_version(self) -> str:
        suffix = 'with_fewshots' if '[Examples]' in self.prefix_text else 'no_fewshots'
        if self.readout_mode == 'cls':
            return f'{PROMPT_VERSION}:{suffix}'
        return f'{PROMPT_VERSION}:{suffix}:readout_{self.readout_mode}'

    def _truncate_case(self, case_ids: List[int]) -> List[int]:
        if len(case_ids) <= self.case_budget:
            return case_ids
        usable = self.case_budget - len(self.omission_ids)
        if usable < 2:
            return case_ids[:self.case_budget]
        head = max(1, int(usable * self.case_head_fraction))
        tail = usable - head
        return case_ids[:head] + self.omission_ids + case_ids[-tail:]

    def encode(self, case_text: str) -> Dict[str, torch.Tensor]:
        case_ids = self.tokenizer(case_text, add_special_tokens=False)['input_ids']
        case_ids = self._truncate_case(case_ids)
        combined = self.prefix_ids + case_ids + self.suffix_ids
        input_ids = self.tokenizer.build_inputs_with_special_tokens(combined)
        if len(input_ids) > self.max_length:
            raise RuntimeError(f'Structured truncation failed: {len(input_ids)} > {self.max_length}')
        if self.readout_mode == 'last_token':
            readout_index = len(input_ids) - 1
        else:
            readout_positions = [index for (index, token_id) in enumerate(input_ids) if token_id == self.readout_id]
            if not readout_positions:
                raise RuntimeError(f'{self.readout_mode} readout token was lost during prompt construction')
            readout_index = readout_positions[-1]
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long), 'attention_mask': torch.ones(len(input_ids), dtype=torch.long), 'cls_index': torch.tensor(readout_index, dtype=torch.long)}

class CandidateDataset(Dataset):

    def __init__(self, records: Sequence[Dict[str, Any]], prompt_encoder: StructuredPromptEncoder, y2_positive_min_value: float, evidence_dropout_probability: float=0.0, evidence_dropout_groups: Sequence[str]=EVIDENCE_GROUPS, fixed_masked_evidence_groups: Sequence[str]=(), augmentation_seed: int=42):
        self.records = list(records)
        self.prompt_encoder = prompt_encoder
        self.y2_positive_min_value = y2_positive_min_value
        self.evidence_dropout_probability = evidence_dropout_probability
        self.evidence_dropout_groups = tuple(evidence_dropout_groups)
        self.fixed_masked_evidence_groups = tuple(fixed_masked_evidence_groups)
        self.augmentation_seed = augmentation_seed
        self.epoch = 0
        if not 0.0 <= evidence_dropout_probability <= 1.0:
            raise ValueError('evidence_dropout_probability must be in [0, 1]')
        unknown = sorted((set(self.evidence_dropout_groups) | set(self.fixed_masked_evidence_groups)) - set(EVIDENCE_GROUPS))
        if unknown:
            raise ValueError(f'Unknown evidence groups: {unknown}')
        if self.fixed_masked_evidence_groups and evidence_dropout_probability > 0:
            raise ValueError('fixed evidence masking and stochastic evidence dropout cannot be combined')
        if evidence_dropout_probability > 0 and (not self.evidence_dropout_groups):
            raise ValueError('evidence_dropout_groups cannot be empty when dropout is enabled')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _masked_groups(self, index: int) -> tuple[str, ...]:
        if self.fixed_masked_evidence_groups:
            return self.fixed_masked_evidence_groups
        if self.evidence_dropout_probability <= 0:
            return ()
        rng = random.Random(f'{self.augmentation_seed}|{self.epoch}|{index}|evidence_dropout')
        if rng.random() >= self.evidence_dropout_probability:
            return ()
        return (rng.choice(self.evidence_dropout_groups),)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        masked_groups = self._masked_groups(index)
        encoded = self.prompt_encoder.encode(build_case_text(record, masked_evidence_groups=masked_groups))
        (y1, y2) = map_binary_labels(record, self.y2_positive_min_value)
        encoded.update({'y1': torch.tensor(y1, dtype=torch.float32), 'y2': torch.tensor(y2, dtype=torch.float32), 'family_id': safe(record.get('family_id')), 'candidate_id': candidate_identity(record), 'dataset_index': index, 'masked_evidence_groups': masked_groups})
        return encoded

class CandidateCollator:

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {'input_ids': pad_sequence([item['input_ids'] for item in batch], batch_first=True, padding_value=self.pad_token_id), 'attention_mask': pad_sequence([item['attention_mask'] for item in batch], batch_first=True, padding_value=0), 'cls_index': torch.stack([item['cls_index'] for item in batch]), 'y1': torch.stack([item['y1'] for item in batch]), 'y2': torch.stack([item['y2'] for item in batch]), 'family_id': [item['family_id'] for item in batch], 'candidate_id': [item['candidate_id'] for item in batch], 'dataset_index': torch.tensor([item['dataset_index'] for item in batch]), 'masked_evidence_groups': [item.get('masked_evidence_groups', ()) for item in batch]}

class DistributedRandomFamilyBatchSampler(Sampler[List[int]]):

    def __init__(self, records: Sequence[Mapping[str, Any]], y2_positive_min_value: float, max_candidates_per_family: int, fixed_complete_k: int, rank: int, world_size: int, seed: int, drop_remainder: bool):
        if max_candidates_per_family < 1:
            raise ValueError('max_candidates_per_family must be >= 1')
        if fixed_complete_k < 1:
            raise ValueError('fixed_complete_k must be >= 1')
        self.records = records
        self.y2_positive_min_value = y2_positive_min_value
        self.max_candidates_per_family = max_candidates_per_family
        self.fixed_complete_k = fixed_complete_k
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.drop_remainder = drop_remainder
        self.epoch = 0
        family_to_indices: Dict[str, List[int]] = defaultdict(list)
        for (index, record) in enumerate(records):
            family_to_indices[safe(record.get('family_id'))].append(index)
        self.family_to_indices = dict(family_to_indices)
        self.positive_family_ids: List[str] = []
        self.negative_only_family_ids: List[str] = []
        for (family_id, indices) in sorted(self.family_to_indices.items()):
            positives = [index for index in indices if map_binary_labels(records[index], y2_positive_min_value)[0] == 1.0]
            if not positives:
                self.negative_only_family_ids.append(family_id)
                continue
            if len(positives) > max_candidates_per_family:
                raise ValueError(f'Family {family_id} has {len(positives)} positives, exceeding family_max_candidates_per_family={max_candidates_per_family}.')
            negative_count = len(indices) - len(positives)
            negative_budget = max_candidates_per_family - len(positives)
            boundary_count = max(0, fixed_complete_k - len(positives) + 1)
            if negative_budget < boundary_count:
                raise ValueError(f'Family {family_id} cannot expose the Complete@{fixed_complete_k} boundary with family_max_candidates_per_family={max_candidates_per_family}.')
            if negative_count < negative_budget:
                raise ValueError(f'Family {family_id} has only {negative_count} negatives; {negative_budget} are required for its bounded family batch.')
            self.positive_family_ids.append(family_id)
        if not self.positive_family_ids:
            raise ValueError('Stage 1 family loss requires a y1-positive family')
        if world_size > 1 and (not drop_remainder):
            raise ValueError('Distributed Stage 1 family training requires family_sampler_drop_remainder=true.')
        if len(self.positive_family_ids) % world_size != 0:
            raise ValueError(f'Stage 1 family sampling does not duplicate or drop positive families. The {len(self.positive_family_ids)} positive families are not divisible by world_size={world_size}.')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.positive_family_ids) // self.world_size

    def _family_batch(self, family_id: str) -> List[int]:
        indices = self.family_to_indices[family_id]
        positives = [index for index in indices if map_binary_labels(self.records[index], self.y2_positive_min_value)[0] == 1.0]
        positive_set = set(positives)
        negatives = [index for index in indices if index not in positive_set]
        positives.sort()
        random.Random(f'{self.seed}|{self.epoch}|{family_id}|stage1_family_negatives').shuffle(negatives)
        negative_budget = self.max_candidates_per_family - len(positives)
        batch = positives + negatives[:negative_budget]
        if len(batch) != self.max_candidates_per_family:
            raise RuntimeError(f'Family {family_id} did not fill its bounded Stage 1 family batch')
        return batch

    def __iter__(self) -> Iterator[List[int]]:
        family_ids = list(self.positive_family_ids)
        random.Random(self.seed + self.epoch).shuffle(family_ids)
        rank_family_ids = family_ids[self.rank::self.world_size]
        if len(rank_family_ids) != len(self):
            raise RuntimeError('Stage 1 family sampler produced unequal distributed lengths')
        for family_id in rank_family_ids:
            yield self._family_batch(family_id)
