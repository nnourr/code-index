/**
 * Process input and return structured data.
 */
export function helperFunction(input: string): Record<string, any> {
    return { processed: input.toUpperCase(), length: input.length };
}

export const formatOutput = (data: Record<string, any>): string => {
    return Object.entries(data).map(([k, v]) => `${k}=${v}`).join(", ");
};
