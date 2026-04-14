import { helperFunction, formatOutput } from './utils';
import { UserModel } from './models';

export function main(): string {
    const data = helperFunction("test");
    const user = new UserModel("Alice", "alice@example.com");
    const result = user.validate();
    return formatOutput(data);
}
