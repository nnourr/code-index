export interface Config {
    name: string;
    debug: boolean;
}

export type Result<T> = { success: true; data: T } | { success: false; error: string };
