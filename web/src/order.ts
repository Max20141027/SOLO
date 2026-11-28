// The order of dips the user last looked at in the table, so a dip page can step
// to the next or previous one in that same order.
const orders = new Map<string, string[]>();
export const setOrder = (runId: string, ids: string[]) => orders.set(runId, ids);
export const getOrder = (runId: string) => orders.get(runId);
