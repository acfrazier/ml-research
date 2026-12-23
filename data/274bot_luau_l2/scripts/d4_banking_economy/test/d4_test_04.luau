manifest {
    apiVersion = 2,
    name = "Ore Consolidator and Regear",
    version = "1.0",
    author = "SmelterBank",
    description = "Bank backpack, pull noted Iron ore with withdrawX, and unnoted Sharks.",
    category = "Banking",
    tags = { "banking", "stand", "noted", "withdrawX" },
    settings = {
        oreBatch = { type = "number", default = 50, min = 1, max = 5000, label = "Noted Iron ore count" },
        sharkAction = {
            type = "string",
            default = "Withdraw-5",
            options = { "Withdraw-1", "Withdraw-5", "Withdraw-10" },
            label = "Shark withdraw option",
        },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        api.bank.openStand(3221, 3216, 0, "npc", {
            name = "Banker",
            stand_op = 1,
            choose = "Bank",
        })
        api.wait()
        local dep = api.bank.depositAll()
        if dep.status ~= "done" then
            api.stop("DepositAll failed: " .. dep.status)
        end
        local oreStock = api.bank.count("Iron ore") or 0
        local coinStock = api.bank.count("Coins") or 0
        local wantOre = api.settings.num("oreBatch", 50)
        api.log("Bank totals -> Iron ore:", oreStock, "Coins:", coinStock)
        if oreStock >= wantOre then
            local gen = api.bank.generation()
            api.bank.setNoteMode(true)
            api.wait()
            api.bank.withdrawX({
                name = "Iron ore",
                count = wantOre,
                bank_item_id = 440,
                lands_as_id = 441,
                action = "Withdraw-X",
                bank_generation = gen,
            })
            api.wait()
            api.bank.setNoteMode(false)
            api.wait()
        end
        api.bank.withdraw("Shark", api.settings.str("sharkAction", "Withdraw-5"))
        api.wait()
        local closed = api.bank.close()
        api.stop("Consolidation finished; bank close=" .. closed.status)
    end,
    onStop = function(reason: string)
        api.log("Ore Consolidator stopped:", reason)
    end,
}
