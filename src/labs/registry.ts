import { xorLab } from './ch03-neural-networks/xor';
import { chapterSlugs } from './chapters';
import { type LabDefinition, labSchema } from './schema';

export const labs: LabDefinition[] = [xorLab];

const parsed = labs.map((l) => labSchema.parse(l));

/** Path of a lab without locale, e.g. /learn/neural-networks/perceptron-xor/ */
export const labPath = (lab: Pick<LabDefinition, 'chapter' | 'slug'>) => `/learn/${chapterSlugs[lab.chapter]}/${lab.slug}/`;

export const labRouteParams = () => parsed.map((l) => ({ chapter: chapterSlugs[l.chapter], lab: l.slug }));

export const findLab = (chapter: string, slug: string) => parsed.find((l) => chapterSlugs[l.chapter] === chapter && l.slug === slug);

export const firstLab = parsed[0]!;
