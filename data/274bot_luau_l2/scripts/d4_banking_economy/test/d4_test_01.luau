manifest {
    apiVersion = 2,
    name = "Karambwan Booth Preset",
    version = "1.0",
    author = "ComboBank",
    description = "Open an exact bank booth and withdraw a counted Cooked karambwan stack.",
    category = "Banking",
    tags = { "banking", "booth", "withdrawX", "karambwan" },
    settings = {
        amount = { type = "number", default = 6, min = 1, max = 28, label = "Karambwan count" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        api.walk.nearestBank()
        api.wait()
        api.bank.openBooth(3221, 3215, 0, 2213, {
            name = "Bank booth",
            action = "Bank",
        })
        api.wait()
        local want = api.settings.num("amount", 6)
        local stock = api.bank.count("Cooked karambwan") or 0
        if stock < want then
            api.bank.closeNow()
            api.stop("Not enough Cooked karambwan in bank")
        end
        local gen = api.bank.generation()
        api.bank.withdrawX({
            name = "Cooked karambwan",
            count = want,
            bank_item_id = 3144,
            lands_as_id = 3144,
            action = "Withdraw-X",
            bank_generation = gen,
        })
        api.wait()
        api.bank.closeNow()
        api.log("Withdrew", want, "Cooked karambwan at generation", gen)
        api.stop("Karambwan preset loaded")
    end,
}
