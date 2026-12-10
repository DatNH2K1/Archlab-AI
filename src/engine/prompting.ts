import { z } from 'zod';

/**
 * Lab 10.6: prompting a small instruction-tuned LLM (SmolLM2-360M-Instruct) that runs in the browser. Five test tasks,
 * each graded by a strict checker on the model's final answer; the learner builds the prompt from parts.
 */

export const PROMPT_MODEL = 'HuggingFaceTB/SmolLM2-360M-Instruct';

export const promptConfigSchema = z.object({
  /** Say exactly what to return and in which format. */
  instructions: z.boolean(),
  /** Number of worked examples shown before the question (few-shot). */
  shots: z.number().int().min(0).max(3),
  /** Ask the model to reason step by step before the final answer. */
  chainOfThought: z.boolean(),
  /** Sampling temperature; 0 is greedy. */
  temperature: z.number().min(0).max(1.5),
});
export type PromptConfig = z.infer<typeof promptConfigSchema>;
export type PromptMetrics = { tasks_correct: number };

type Example = { input: string; answer: string; reasoning?: string };
export type PromptTask = {
  id: string;
  /** What the task asks, used as the plain prompt. */
  question: string;
  /** The explicit instruction added when `instructions` is on. */
  instruction: string;
  examples: Example[];
  test: Example;
  /** Pulls the final answer out of the model's reply, or null if it cannot be found. */
  check: (answer: string) => boolean;
};

const norm = (s: string) => s.trim().toLowerCase().replace(/[.!"'`]+$/g, '').trim();

export const promptTasks: PromptTask[] = [
  {
    id: 'sentiment',
    question: 'What is the sentiment of this review?',
    instruction: 'Classify the sentiment of the review. Reply with exactly one word: positive or negative.',
    examples: [
      { input: 'The soup was cold and the waiter ignored us.', answer: 'negative', reasoning: 'Cold food and being ignored are complaints.' },
      { input: 'Lovely staff, and the cake was perfect.', answer: 'positive', reasoning: 'Lovely staff and perfect cake are praise.' },
      { input: 'I waited an hour and the order was wrong.', answer: 'negative', reasoning: 'A long wait and a wrong order are complaints.' },
    ],
    test: { input: 'Not cheap, but honestly the best noodles I have had in years.', answer: 'positive' },
    check: (a) => norm(a) === 'positive',
  },
  {
    id: 'date',
    question: 'When is the meeting?',
    instruction: 'Extract the date and write it in the format YYYY-MM-DD. Reply with the date only.',
    examples: [
      { input: 'The concert is on March 3, 2024.', answer: '2024-03-03', reasoning: 'March is month 03, day 3 is 03.' },
      { input: 'We fly out on 21 July 2023.', answer: '2023-07-21', reasoning: 'July is month 07, the day is 21.' },
      { input: 'Payment is due by January 9, 2025.', answer: '2025-01-09', reasoning: 'January is month 01, day 9 is 09.' },
    ],
    test: { input: 'The team meeting moved to the 5th of November 2025.', answer: '2025-11-05' },
    check: (a) => /\b2025-11-05\b/.test(a) && a.trim().length <= 14,
  },
  {
    id: 'arithmetic',
    question: 'How many apples are left?',
    instruction: 'Solve the word problem. Give the final answer as a single number.',
    examples: [
      { input: 'Tom has 2 bags with 5 sweets each. He eats 3. How many sweets are left?', answer: '7', reasoning: '2 bags × 5 sweets = 10. 10 − 3 = 7.' },
      { input: 'A shelf has 4 rows of 6 books. 5 books are lent out. How many books are on the shelf?', answer: '19', reasoning: '4 × 6 = 24. 24 − 5 = 19.' },
      { input: 'Mai buys 3 packs of 8 pens and gives away 4. How many pens does she have?', answer: '20', reasoning: '3 × 8 = 24. 24 − 4 = 20.' },
    ],
    test: { input: 'Lan has 3 baskets with 7 apples each. She gives 5 apples to her friend. How many apples are left?', answer: '16' },
    check: (a) => norm(a).replace(/[^0-9]/g, '') === '16',
  },
  {
    id: 'json',
    question: 'Who is this person?',
    instruction: 'Return a JSON object with the keys "name" (string) and "age" (number). Reply with the JSON only.',
    examples: [
      { input: 'My neighbour Anna turned 34 last week.', answer: '{"name": "Anna", "age": 34}', reasoning: 'The name is Anna, the age is 34.' },
      { input: 'Ben, aged 12, won the race.', answer: '{"name": "Ben", "age": 12}', reasoning: 'The name is Ben, the age is 12.' },
      { input: 'At 70, grandpa Joe still swims daily.', answer: '{"name": "Joe", "age": 70}', reasoning: 'The name is Joe, the age is 70.' },
    ],
    test: { input: 'Our new intern, Minh, is 23 years old.', answer: '{"name": "Minh", "age": 23}' },
    check: (a) => {
      const m = a.match(/\{[^{}]*\}/);
      if (!m) return false;
      try { const o = JSON.parse(m[0]) as { name?: unknown; age?: unknown }; return o.name === 'Minh' && o.age === 23; } catch { return false; }
    },
  },
  {
    id: 'odd-one-out',
    question: 'Which word does not belong?',
    instruction: 'Find the word that does not belong to the group. Reply with that word only.',
    examples: [
      { input: 'apple, banana, carrot, mango', answer: 'carrot', reasoning: 'Apple, banana and mango are fruits; carrot is a vegetable.' },
      { input: 'red, blue, green, chair', answer: 'chair', reasoning: 'Red, blue and green are colours; chair is furniture.' },
      { input: 'dog, cat, rose, horse', answer: 'rose', reasoning: 'Dog, cat and horse are animals; rose is a flower.' },
    ],
    test: { input: 'piano, guitar, violin, hammer', answer: 'hammer' },
    check: (a) => norm(a) === 'hammer',
  },
];

export type ChatMessage = { role: 'system' | 'user' | 'assistant'; content: string };

/** Builds the chat for one task from the learner's prompt parts. */
export function buildPrompt(task: PromptTask, cfg: PromptConfig): ChatMessage[] {
  const head = cfg.instructions ? task.instruction : task.question;
  const tail = cfg.chainOfThought
    ? 'Think step by step. Then write the final answer on the last line, after "Answer:".'
    : cfg.instructions ? 'Write the final answer on the last line, after "Answer:".' : '';
  const shot = (e: Example) => cfg.chainOfThought && e.reasoning ? `${e.reasoning}\nAnswer: ${e.answer}` : cfg.instructions || cfg.chainOfThought ? `Answer: ${e.answer}` : e.answer;
  const msgs: ChatMessage[] = [];
  for (const e of task.examples.slice(0, cfg.shots)) {
    msgs.push({ role: 'user', content: [head, e.input, tail].filter(Boolean).join('\n\n') }, { role: 'assistant', content: shot(e) });
  }
  msgs.push({ role: 'user', content: [head, task.test.input, tail].filter(Boolean).join('\n\n') });
  return msgs;
}

/** The final answer: what follows the last "Answer:", or else the last non-empty line. */
export function finalAnswer(reply: string) {
  const m = [...reply.matchAll(/answer\s*[:：]\s*(.+)/gi)].pop();
  if (m) return m[1]!.trim();
  const lines = reply.split('\n').map((l) => l.trim()).filter(Boolean);
  return lines.pop() ?? '';
}

export const gradeReply = (task: PromptTask, reply: string) => task.check(finalAnswer(reply));
