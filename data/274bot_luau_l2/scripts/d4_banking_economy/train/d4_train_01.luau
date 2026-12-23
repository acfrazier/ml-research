manifest {
    apiVersion = 2,
    name = "Nearest Bank Shark Restock",
    version = "1.0",
    author = "VaultOps",
    description = "Deposit backpack contents at the nearest bank and withdraw Sharks.",
    category = "Banking",
    tags = { "banking", "restock", "food" },
    settings = {
        foodItem = { type = "string", default = "Shark", label = "Food item" },
        withdrawAction = {
            type = "string",
            default = "Withdraw-10",
            options = { "Withdraw-1", "Withdraw-5", "Withdraw-10", "Withdraw-All" },
            label = "Withdraw option",
        },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local opened = api.bank.openNearest()
        if opened.status ~= "done" then
            api.stop("Could not open bank: " .. opened.status)
        end
        local dep = api.bank.depositAll()
        if dep.status ~= "done" then
            api.stop("Deposit failed: " .. dep.status)
        end
        local food = api.settings.str("foodItem", "Shark")
        local stock = api.bank.count(food) or 0
        api.log("Bank stock of", food, ":", stock)
        if stock > 0 then
            api.bank.withdraw(food, api.settings.str("withdrawAction", "Withdraw-10"))
            api.wait()
        end
        local closed = api.bank.close()
        if closed.status ~= "done" then
            api.stop("Bank close returned: " .. closed.status)
        end
        api.stop("Restocked " .. food .. " cleanly")
    end,
    onStop = function(reason: string)
        api.log("Restock finished:", reason)
    end,
}
