const SMALL = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];

/** A count to start a sentence with: "Three", "14". */
export const words = (n) => SMALL[n] || String(n);

/** "1 answer", "5 answers" */
export const plural = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
