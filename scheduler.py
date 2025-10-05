# A scheduler for a static dual-issue superscalar processor

import numpy as np
import os
from MIFWriter import writeDM

def schedule(initDirectory):
    with open(os.path.join(initDirectory, 'rescheduled.txt'), 'w') as file:
        pass

    # Instruction decoding and block identification
    blocks = []
    instructions = []
    label = None
    doSchedule = True
    labels = dict()
    labelPos = dict()
    memoryLocs = dict()
    location = 0
    psuedo = []
    labelImm = dict()
    with open(os.path.join(initDirectory, 'code.txt')) as file:
        start = None
        current = -1
        section = -1
        for l in file:
            l = l.upper()
            if l.find('#') != -1:
                l = l[: l.find('#')]
            line = l.strip().upper()

            if not line:
                continue
            
            dat = line.find('.DATA')
            txt = line.find('.TEXT')
            if dat != -1:
                section = 0
                line = line[dat+len('.DATA')+1:].strip()
            elif txt != -1:
                section = 1
                line = line[txt+len('.TEXT')+1:].strip()
            
            if not line:
                continue
            if section == 0:
                parts = [part.strip() for part in line.split(':')]
                memoryName = parts[0]
                parts = [part.strip() for part in parts[1].split(maxsplit=1)]
                directive = parts[0][parts[0].find('.')+1:]
                if len(parts) > 1:
                    elements = [int(element.strip(), 0) for element in parts[1].split(',')]
                else:
                    elements = None
                if directive == 'SPACE':
                    if elements:
                        memoryLocs[memoryName] = (location, None)
                        location += elements[0]
                    else:
                        memoryLocs[memoryName] = (location, None)
                        location += 1
                else:
                    memoryLocs[memoryName] = (location, elements)
                    location += len(elements)

            elif section == 1:
                if ':' in line:
                    parts = [part.strip() for part in line.split(':', maxsplit=1)]
                    if start is not None:
                        blocks.append((start, current))
                    start = None
                    label = parts[0]
                    labels[current+1] = label
                    labelPos[label] = current+1
                    line = parts[1]
                    l = parts[1]
                if not line:
                    continue

                # The current line is an instruction
                current += 1
                instructions.append(dict())
                if start is None:
                    start = current
                    if label:
                        instructions[current]['label'] = label
                        label = None
                
                # Instruction decode
                line = line.replace(',', ' ')
                parts = [part.strip() for part in line.split()]
                instructions[current]['destReg'] = None
                instructions[current]['usedRegs'] = tuple()
                if parts[0] in ('BGEZ', 'BLTZ'):
                    instructions.append(dict())
                    psuedo.append((current, parts))
                    current += 1
                    instructions[current]['type'] = 'branch'
                else:
                    instructions[current]['string'] = l
                    if parts[0] in ('BEQ', 'BNE'):
                        instructions[current]['type'] = 'branch'
                        instructions[current]['usedRegs'] = (parts[1], parts[2])
                    elif parts[0] in ('J', 'JAL'):
                        instructions[current]['type'] = 'branch'
                        if parts[0] == 'JAL':
                            instructions[current]['usedRegs'] = ('$31',)
                    elif parts[0] == 'JR':
                        instructions[current]['jr'] = True
                        instructions[current]['type'] = 'branch'
                        instructions[current]['usedRegs'] = (parts[1],)
                    elif parts[0] in ('ADD', 'SUB', 'AND', 'OR', 'XOR', 'NOR', 'SLT', 'SGT'):
                        instructions[current]['type'] = 'operation'
                        instructions[current]['destReg'] = parts[1]
                        instructions[current]['usedRegs'] = (parts[2], parts[3])
                    elif parts[0] in ('ADDI', 'ORI', 'XORI', 'ANDI', 'SLTI', 'SLL', 'SRL'):
                        instructions[current]['type'] = 'operation'
                        instructions[current]['destReg'] = parts[1]
                        instructions[current]['usedRegs'] = (parts[2],)
                        try:
                            instructions[current]['immediate'] = int(parts[3], 0)
                        except:
                            labelImm[current] = parts[3]
                            
                    elif parts[0] == 'SW':
                        instructions[current]['type'] = 'store'
                        usedReg = parts[-1]
                        usedReg = usedReg[usedReg.find('(')+1: usedReg.find(')')]
                        instructions[current]['usedRegs'] = (parts[1], usedReg)
                    elif parts[0] == 'LW':
                        instructions[current]['type'] = 'load'
                        instructions[current]['destReg'] = parts[1]
                        usedReg = parts[-1]
                        usedReg = usedReg[usedReg.find('(')+1: usedReg.find(')')]
                        instructions[current]['usedRegs'] = (usedReg,)
                    elif parts[0] == 'NOP':
                        instructions[current]['type'] = 'nop'
                    else:
                        print(f'Instruction {l} could not be decoded')
                        exit(1)
                
                if instructions[current]['type'] == 'branch':
                    blocks.append((start, current))
                    start = None
        if start is not None:
            blocks.append((start, current))

    
    
    usedRegisters = set()
    usedRegisters.add('$0')
    allRegisters = set()
    for i in range(32):
        allRegisters.add(f'${i}')
    for instruction in instructions:
        usedRegisters.add(instruction.get('destReg', '$0'))
    freeRegisters = allRegisters - usedRegisters - set(('$31'),)

    if freeRegisters:
        freeRegisters = list(freeRegisters)
    else:
        # Fallback case
        freeRegisters = ['$1']
    if psuedo:
        pointer = 0
        for (first, parts) in psuedo:
            tempReg = freeRegisters[(pointer)%len(freeRegisters)]
            if parts[0] == 'BGEZ':
                instructions[first]['type'] = 'operation'
                instructions[first]['destReg'] = tempReg
                instructions[first]['usedRegs'] = (parts[1],)
                instructions[first]['string'] = f"SLT {tempReg}, {parts[1]}, $0"
                
                instructions[first+1]['type'] = 'branch'
                instructions[first+1]['usedRegs'] = (tempReg, '$0')
                instructions[first+1]['string'] = f"BEQ {tempReg}, $0, {parts[2]}"
            elif parts[0] == 'BLTZ':
                instructions[first]['type'] = 'operation'
                instructions[first]['destReg'] = tempReg
                instructions[first]['usedRegs'] = (parts[1],)
                instructions[first]['string'] = f"SLTI {tempReg}, {parts[1]}, 0"
                
                instructions[first+1]['type'] = 'branch'
                instructions[first+1]['usedRegs'] = (tempReg, '$0')
                instructions[first+1]['string'] = f"BNE {tempReg}, $0, {parts[2]}"
            pointer += 1

    writeDM(memoryLocs)
    
    for start, end in blocks:
        if doSchedule:
        # A block is identified by a start and end index, we want to return an optimal reordering of the indices in between
            incoming = {i: dict() for i in range(start, end+1)}
            outgoing = {i: dict() for i in range(start, end+1)}
            criticalPath = dict()
            # Indicates if the block ends with a branch instruction, since a branch cannot be reordered within a block
            branchEnd = False

            for inst in range(start, end+1):
                if inst == end and instructions[inst]['type'] == 'branch':
                    branchEnd = True
                written = False
                accountedFor = set()
                for earlierInst in range(inst-1, start-1, -1):
                    if instructions[earlierInst]['destReg'] in instructions[inst]['usedRegs'] and instructions[earlierInst]['destReg'] not in accountedFor:
                        accountedFor.add(instructions[earlierInst]['destReg'])
                        if earlierInst not in incoming[inst]:
                            incoming[inst][earlierInst] = 1+int(instructions[earlierInst]['type'] == 'load')
                            outgoing[earlierInst][inst] = 1+int(instructions[earlierInst]['type'] == 'load')
                    if (instructions[inst].get('destReg', None) and not written and
                        instructions[inst]['destReg'] in instructions[earlierInst]['usedRegs']):
                        if earlierInst not in incoming[inst]:
                            incoming[inst][earlierInst] = 0
                            outgoing[earlierInst][inst] = 0
                    if (instructions[inst].get('destReg', None) and not written and
                        instructions[inst]['destReg'] == instructions[earlierInst]['destReg']):
                        if earlierInst not in incoming[inst]:
                            incoming[inst][earlierInst] = 0
                            outgoing[earlierInst][inst] = 0
                        written = True

            # Critical path calculation. groundTruths are nodes for which we have exhausted the possible paths to and are thus sure of their critical path value
            reachedTimes = dict()
            groundTruths = set()
            for inst in range(start, end+1):
                if len(outgoing[inst]) == 0:
                    criticalPath[inst] = 0
                    groundTruths.add(inst)
            
            while len(groundTruths) > 0:
                node = groundTruths.pop()
                for previous in incoming[node]:
                    reachedTimes[previous] = reachedTimes.get(previous, 0) + 1
                    criticalPath[previous] = max(criticalPath.get(previous, 0), criticalPath[node]+incoming[node][previous])
                    if reachedTimes[previous] == len(outgoing[previous]):
                        groundTruths.add(previous)
            timeStep = 0
            ordering = list()
            remaining = [i for i in range(start, end+int(not branchEnd))]
            packets = []
            
            # An implicit assumption here is that the first instruction in a block is always the first instruction in a packet
            # This is not always true, but when it's not, we will either sync up to this case or run an equally efficient pairing of instructions
            while remaining:
                # Decrement/remove latencies from the last two dependencies, assuming a maximal latency of 2
                for packet in packets[-2:]:
                    for instruction in packet:
                        removalList, decrementList = [], []
                        for inst, latency in outgoing[instruction].items():
                            if latency <= 1:
                                removalList.append(inst)
                            else:
                                decrementList.append(inst)
                        for removal in removalList:
                            del incoming[removal][instruction]
                            del outgoing[instruction][removal]
                        for decrem in decrementList:
                            incoming[decrem][instruction] -= 1
                            outgoing[instruction][decrem] -= 1
                packets.append(list())
                options = []
                for instruction in remaining:
                    maximum = -1
                    for nextInst, latency in outgoing[instruction].items():
                        maximum = max(maximum, latency)
                    if len(incoming[instruction]) == 0:
                        options.append(((instruction,), maximum))
                    elif len(incoming[instruction]) == 1 and next(iter(incoming[instruction].values())) == 0:
                        options.append(((next(iter(incoming[instruction])), instruction), maximum))

                # Using the fact that python's sort is stable, we order our sorting calls in increasing importance, each call being a tiebreaker for the next;
                # We first sort by length of the sequence, favoring couples of instructions
                options.sort(key= lambda x: len(x[0]), reverse=True)
                # We favor instructions that will have a higher latency ahead of them
                options.sort(key= lambda x: x[1], reverse=True)
                # We ultimately choose instructions that have the highest critical path, as it represents the minimal possible amount of remaining packets
                options.sort(key= lambda x: max(criticalPath[node] for node in x[0]), reverse=True)

                for option in options:
                    if len(packets[-1]) + len(option[0]) <= 2:
                        for instruction in option[0]:
                            remaining.remove(instruction)
                            packets[-1].append(instruction)
                    if len(packets[-1]) == 2:
                        break
            if branchEnd:
                if not packets:
                    packets.append([end])
                elif len(packets[-1]) == 2:
                    packets.append([end])
                else:
                    packets[-1].append(end)

        else:
            packets = []
            for instroo in range(start, end+1):
                if not packets:
                    packets.append([instroo])
                elif len(packets[-1]) == 2:
                    packets.append([instroo])
                else:
                    packets[-1].append(instroo)

        print(packets)

        with open(os.path.join(initDirectory, 'rescheduled.txt'), 'a') as file:
            label = instructions[start].get('label', None)
            if label:
                file.write(label+':\n')
            recentlyWrittenRegs = []
            for packet in packets:
                for instruction in packet:
                    prefix = ""
                    if instruction in labelImm:
                        lastPart = instructions[instruction]['string'].rfind(',')
                        beforeImm = instructions[instruction]['string'][:lastPart+1]
                        label = instructions[instruction]['string'][lastPart+1:].strip().upper()
                        instructions[instruction]['string'] = beforeImm + " " + str(labelPos[label])
                    if instructions[instruction]['type'] in ('load', 'store'):
                        start = instructions[instruction]['string'].rfind(',')
                        last = instructions[instruction]['string'].rfind('(')
                        label = instructions[instruction]['string'][start+1: last].strip()
                        target = memoryLocs.get(label.upper(), None)
                        if target:
                            target = target[0]
                            instructions[instruction]['string'] = instructions[instruction]['string'][:start+1] + ' ' + str(target) + instructions[instruction]['string'][last:]
                    if instructions[instruction].get('jr', False):
                        for removed, i in enumerate(range(len(recentlyWrittenRegs)-1, -1, -1)):
                            if removed == 5:
                                break
                            if recentlyWrittenRegs[i] in instructions[instruction]['usedRegs']:
                                prefix = 'NOP\n'*(5-removed)
                    recentlyWrittenRegs.append(instructions[instruction].get('destReg', False))
                    instring = instructions[instruction]['string'].strip()
                    file.write(prefix+instring+'\n')


    with open(os.path.join(initDirectory, 'rescheduled.txt'), 'a') as file:
        label = labels.get(current+1, None)
        if label:
            file.write(label+':\n')
