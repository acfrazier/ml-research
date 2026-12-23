manifest {
    apiVersion = 2,
    name = "NPC Banker Noted Puller",
    version = "1.0",
    author = "MintOps",
    description = "Open an NPC bank stand and withdraw bars in noted form.",
    category = "Banking",
    tags = { "banking", "npc", "noted" },
    settings = {
        item = { type = "string", default = "Iron bar", label = "Item to note" },
        minimumStock = { type = "number", default = 10, min = 1, max = 5000, label = "Min bank stock" },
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
        local item = api.settings.str("item", "Iron bar")
        local available = api.bank.count(item)
        if available == nil then
            api.stop("Bank contents not observable")
        end
        local minStock = api.settings.num("minimumStock", 10)
        if available < minStock then
            api.bank.close()
            api.stop(string.format("Stock too low: %d < %d", available, minStock))
        end
        api.bank.setNoteMode(true)
        api.wait()
        api.bank.withdraw(item, "Withdraw-All")
        api.wait()
        api.bank.setNoteMode(false)
        local closed = api.bank.close()
        api.log("Pulled noted", item, "from stock", available, "close:", closed.status)
        api.stop("Noted pull complete")
    end,
}
