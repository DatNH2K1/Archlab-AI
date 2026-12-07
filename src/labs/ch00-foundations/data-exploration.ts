import type { LabDefinition } from '../schema';

/** Lab 0.4 Data exploration: find which columns relate to the score. */
export const dataExplorationLab: LabDefinition = {
  id: 'ch00.data-exploration',
  slug: 'data-exploration',
  chapter: 'ch00',
  modality: 'tabular',
  playground: 'explore',
  seed: 7,
  initialConfig: {
    numRows: 300,
    xFeature: 'study',
    yFeature: 'score',
    picks: [],
  },
  locked: ['numRows'],
  stars: [
    [{ metric: 'correct_picks', op: '>=', value: 1 }],
    [{ metric: 'correct_picks', op: '>=', value: 2 }],
    [{ metric: 'correct_picks', op: '>=', value: 3 }],
  ],
  solution: {
    numRows: 300,
    xFeature: 'study',
    yFeature: 'score',
    picks: ['study', 'absences', 'phone'],
  },
  naive: [{
    numRows: 300,
    xFeature: 'study',
    yFeature: 'score',
    picks: [],
  }, {
    numRows: 300,
    xFeature: 'study',
    yFeature: 'score',
    picks: ['shoe', 'commute', 'sleep'],
  }],
};
