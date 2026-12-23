--!nonstrict
manifest {
    apiVersion = 2,
    name = "Synchronized Squad Restock",
    version = "1.0.0",
    author = "274bot",
    description = "Banks loot, restocks Sharks, and shares per-member stock levels over team signals.",
    category = "Team",
    tags = { "team", "bank", "restock" },
    settings = {
        food = { type = "string", default = "Shark", label = "Food to withdraw" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team state missing")
        end

        local opened = api.bank.openNearest()
        if opened.status ~= "done" then
            api.stop("bank open failed: " .. (opened.reason or opened.status))
        end

        api.bank.depositAll()
        local food = api.settings.str("food", "Shark")
        local stock = api.bank.count(food) or 0
        if stock > 0 then
            api.bank.withdraw(food, "Withdraw-5")
            api.wait()
        end
        api.bank.close()

        api.team.signal("restock", {
            banked = true,
            sharkStock = stock,
            role = st.role,
        }, { scope = "member" })
        api.wait()

        api.log("restocked role", st.role, "stock=" .. tostring(stock), "phase=" .. tostring(api.team.get("phase", "team")))
        api.team.signal("restock", nil)
        api.wait()
        api.stop("squad restock complete")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
