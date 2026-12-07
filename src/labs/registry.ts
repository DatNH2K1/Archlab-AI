import { xorLab } from './ch03-neural-networks/xor';
import { type LabDefinition, labSchema } from './schema';

export const labs: LabDefinition[] = [xorLab];

export const labsById = new Map(labs.map((l) => [l.id, labSchema.parse(l)]));
