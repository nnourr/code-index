export interface Validatable {
    validate(): boolean;
}

export class BaseModel {
    constructor(public id: string) {}
}

export class UserModel extends BaseModel implements Validatable {
    constructor(public name: string, public email: string) {
        super(name);
    }

    validate(): boolean {
        return this.email.includes("@");
    }
}
