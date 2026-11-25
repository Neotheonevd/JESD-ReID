import sys

with open(sys.argv[1], 'r') as f:
    lines = f.read().split('\n')

# Find the exact lines to modify
changes = []

# 1. Find `self.use_ot` line and add `self.use_allocation` after it
for i, line in enumerate(lines):
    if 'self.use_ot = float' in line:
        changes.append((i + 1, [
            '        self.use_allocation = (',
            '            float(cfg.CODA.BALANCE_WEIGHT) > 0.0 or',
            '            float(cfg.CODA.get("ALLOCATION_ENTROPY_WEIGHT", 0.0)) > 0.0',
            '        )',
        ]))
        break

# 2. Find end of _identity_selection_output (after `},` then `)` then blank line + `# ===`)
for i, line in enumerate(lines):
    # Look for the closing "}" of _identity_selection_output, then ")" then "    # ====="
    if i > 420 and i < 475 and line.strip() == '    # =============================================================':
        prev_line = lines[i-1].strip()
        if prev_line.startswith('#'):  # This is the forward section
            insert_pos = i - 2  # After the blank line before ===
            while lines[insert_pos].strip() == '':
                insert_pos -= 1
            insert_pos += 1  # After the blank line
        else:
            continue
        changes.append((insert_pos, [
            '',
            '    @staticmethod',
            '    def _identity_split(',
            '        features: Tensor,',
            '    ) -> SplitFeature:',
            '        """Identity allocation: all features go to common, specific=0."""',
            '        zero = torch.zeros_like(features)',
            '        gate = torch.ones(features.shape[0], features.shape[-1],',
            '                        device=features.device, dtype=features.dtype)',
            '        return SplitFeature(',
            '            common=features, specific=zero, gate=gate, losses={},',
            '            statistics={',
            '                "gate_mean": torch.tensor(1.0, device=features.device),',
            '                "gate_std": torch.tensor(0.0, device=features.device),',
            '            },',
            '        )',
        ]))
        break

# 3. Replace the three allocation calls
for i, line in enumerate(lines):
    if 'rgb_split = self.allocation(selected.rgb)' in line:
        # Verify context
        if 'nir_split = self.allocation(selected.nir)' in lines[i+1]:
            changes.append((i, [
                '        if self.use_allocation:',
                '            rgb_split = self.allocation(selected.rgb)',
                '            nir_split = self.allocation(selected.nir)',
                '            tir_split = self.allocation(selected.tir)',
                '        else:',
                '            rgb_split = self._identity_split(selected.rgb)',
                '            nir_split = self._identity_split(selected.nir)',
                '            tir_split = self._identity_split(selected.tir)',
            ], 3))  # Replace 3 lines starting at i
        break

# Apply changes in reverse order so indices stay valid
changes.sort(key=lambda x: x[0], reverse=True)

for pos, new_lines, *replace_count in changes:
    n = replace_count[0] if replace_count else 0
    if n > 0:
        lines[pos:pos+n] = new_lines
    else:
        for j, line in enumerate(new_lines):
            lines.insert(pos + j, line)

with open(sys.argv[1], 'w') as f:
    f.write('\n'.join(lines))

print(f"Patched {sys.argv[1]} with {len(changes)} changes")
